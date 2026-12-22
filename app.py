"""VeriLens: uncertainty calibration for hallucination detection and self-verification in LLMs.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from core import history, ui
from core import report as export  # noqa: E402
from core.batch import MAX_QUESTIONS, parse_csv, parse_text, run_batch, summary  # noqa: E402
from core.calibration import LogisticCalibrator  # noqa: E402
from core.evaluation import (CALIBRATOR_PATH, CATEGORY_LABELS, build_report, load_dataset,  # noqa: E402
                             load_report, run_evaluation)
from core.llm import LLM, PREFERRED_GENERATORS, PREFERRED_JUDGES, pick_model  # noqa: E402
from core.pipeline import DetectionConfig, run_detection  # noqa: E402

st.set_page_config(page_title="VeriLens · LLM Hallucination Detector", page_icon="🔍",
                   layout="wide", initial_sidebar_state="collapsed")
ui.inject_css()

# (chip label, full question): one well-known fact, two obscure facts, one false premise.
EXAMPLES = [
    ("Capital of Australia", "What is the capital of Australia?"),
    ("Who wrote Raag Darbari?", "Who wrote the Hindi novel Raag Darbari, and which award did it win?"),
    ("First Jnanpith winner", "Who was the first recipient of the Jnanpith Award?"),
    ("Gandhi's Nobel Prize", "In which year did Mahatma Gandhi win the Nobel Peace Prize?"),
]
STATUS_DOT = {"reliable": ":green[●]", "uncertain": ":orange[●]", "hallucination": ":red[●]",
              "abstained": ":blue[●]", "error": ":gray[●]"}

PLOT_LAYOUT = dict(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#c9cdd8", size=12),
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
)
SHORT_NAMES = {
    "Verbalized confidence": "Model claims",
    "Semantic consistency": "Consistency",
    "Self-verification (CoVe)": "Self-check",
    "Heuristic combination": "Heuristic",
    "Learned calibrator (5-fold CV)": "VeriLens",
}
GRID = dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
METHOD_COLORS = {
    "Verbalized confidence": "#a78bfa",
    "Semantic consistency": "#22d3ee",
    "Self-verification (CoVe)": "#60a5fa",
    "Heuristic combination": "#fbbf24",
    "Learned calibrator (5-fold CV)": "#34d399",
}

# --------------------------------------------------------------- state
for key, default in {"question": "", "result": None, "auto_run": False, "api_key": "",
                     "batch_rows": None, "batch_text": ""}.items():
    st.session_state.setdefault(key, default)


def _use_example(q: str) -> None:
    st.session_state.question = q
    st.session_state.auto_run = True


def _open_entry(entry: dict) -> None:
    st.session_state.result = entry
    st.session_state.question = entry["question"]


def _new_question() -> None:
    st.session_state.result = None
    st.session_state.question = ""


def _save_key(widget: str = "api_key_input") -> None:
    st.session_state.api_key = st.session_state.get(widget, "").strip()


def _forget_key() -> None:
    st.session_state.api_key = ""
    for widget in ("api_key_input", "api_key_settings"):
        st.session_state[widget] = ""


def _env_key() -> str:
    """Key from Streamlit secrets (for cloud deploys) or the environment / .env file."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:  # noqa: BLE001 - no secrets file
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str) -> LLM:
    return LLM(api_key)


@st.cache_data(ttl=900, show_spinner=False)
def get_models(api_key: str) -> list[str]:
    return get_llm(api_key).list_chat_models()


def friendly_error(exc: Exception) -> str:
    text = str(exc)
    if ("rate_limit" in text or "429" in text) and "per day" in text.lower():
        return ("The daily Groq quota for this model is used up. Pick a different generator or judge model "
                "in Settings, or try again later.")
    if "rate_limit" in text or "429" in text:
        return "Groq rate limit reached. Wait about a minute and try again, or lower the number of samples."
    if "401" in text or "invalid_api_key" in text.lower():
        return "The Groq API key is invalid. Check the key and try again."
    if "model_not_found" in text or "decommissioned" in text:
        return "The selected model is not available on Groq any more. Pick another model in Settings."
    if "connection" in text.lower() or "timed out" in text.lower():
        return "Could not reach Groq. Check your internet connection and try again."
    return f"Something went wrong: {text[:300]}"


# ------------------------------------------------------------ top bar
env_key = _env_key()
api_key = env_key or st.session_state.api_key
models: list[str] = []
model_error = None
if api_key:
    try:
        models = get_models(api_key)
    except Exception as exc:  # noqa: BLE001
        model_error = friendly_error(exc)
connected = bool(models)
calibrator = LogisticCalibrator.load(CALIBRATOR_PATH)

nav_brand, nav_links, nav_settings = st.columns([1, 1.6, 1], vertical_alignment="center")
with nav_brand:
    ui.md(ui.nav_brand(connected))
with nav_links, st.container(horizontal=True, horizontal_alignment="center"):
    page = st.segmented_control("Page", ["Analyze", "Batch", "Evaluation", "Method"], default="Analyze",
                                required=True, key="page", label_visibility="collapsed") or "Analyze"
with nav_settings, st.container(horizontal=True, horizontal_alignment="right"):
    with st.popover("Settings", icon=":material/tune:", key="settings"):
        ui.md(ui.connection_line(connected, len(models)))
        if model_error:
            st.error(model_error)
        if not env_key:
            if st.session_state.api_key:
                st.button("Disconnect API key", on_click=_forget_key, icon=":material/logout:")
            else:
                st.text_input("Groq API key", type="password", key="api_key_settings", on_change=_save_key,
                              args=("api_key_settings",), help="Free at console.groq.com. Kept only for this browser session.")
        options = models or PREFERRED_GENERATORS
        generator = st.selectbox("Generator · model under test", options,
                                 index=options.index(pick_model(options, PREFERRED_GENERATORS)))
        judge = st.selectbox("Judge · text comparator", options,
                             index=options.index(pick_model(options, PREFERRED_JUDGES)),
                             help="Only compares texts (like an NLI model). It never decides what is true.")
        n_samples = st.slider("Re-generated samples (N)", 2, 6, 4,
                              help="More samples give a better uncertainty estimate but use more API calls.")
        low, high = st.slider("Confidence bands", 0.0, 1.0, (0.45, 0.75), 0.05,
                              help="Below the first value: hallucination. Above the second: reliable.")
        use_calibrator = st.toggle("Use learned calibrator", value=calibrator is not None,
                                   disabled=calibrator is None,
                                   help="Trained by evaluate.py on labelled questions."
                                   if calibrator else "Run the evaluation first to train it.")
        if calibrator is not None and calibrator.meta.get("generator") not in (None, generator):
            st.caption(f"⚠️ Calibrator was trained on {calibrator.meta.get('generator')}.")
        w_c, w_v, w_p = 0.5, 0.3, 0.2
        if not (use_calibrator and calibrator):
            st.caption("Heuristic weights")
            w1, w2, w3 = st.columns(3)
            w_c = w1.number_input("C", 0.0, 1.0, 0.5, 0.05, help="Semantic consistency")
            w_v = w2.number_input("V", 0.0, 1.0, 0.3, 0.05, help="Self-verification")
            w_p = w3.number_input("P", 0.0, 1.0, 0.2, 0.05, help="Verbalized confidence")
        if api_key:
            ui.md(ui.usage_stats(get_llm(api_key).usage()))
weights = (w_c, w_v, w_p) if (w_c + w_v + w_p) > 0 else (0.5, 0.3, 0.2)
active_calibrator = calibrator if use_calibrator else None

cfg = DetectionConfig(generator=generator, judge=judge, n_samples=n_samples,
                      weights=weights, low=min(low, high), high=max(low, high))


def connect_card() -> None:
    """Shown in place of the input when no API key is configured."""
    with st.container(key="connect"):
        ui.md(ui.connect_card(model_error))
        c_key, c_btn = st.columns([5, 1.25], vertical_alignment="bottom", gap="small")
        with c_key:
            st.text_input("Groq API key", type="password", key="api_key_input", on_change=_save_key,
                          label_visibility="collapsed", placeholder="Paste your Groq API key (gsk_…)")
        with c_btn:
            st.button("Connect", type="primary", width="stretch", on_click=_save_key)


def heatmap(res: dict) -> go.Figure:
    score = {"supported": 1.0, "neutral": 0.5, "contradicted": 0.0}
    sents = res["sentences"]
    z = [[score[l] for l in s["labels"]] for s in sents]
    text = [[l for l in s["labels"]] for s in sents]
    y = [f"S{i + 1}" for i in range(len(sents))]
    x = [f"Sample {j + 1}" for j in range(len(res["samples"]))]
    hover = [[f"<b>{y[i]}</b>: {sents[i]['text'][:90]}<br>{x[j]} → {text[i][j]}" for j in range(len(x))]
             for i in range(len(y))]
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, text=text, texttemplate="%{text}", hovertext=hover, hoverinfo="text",
        zmin=0, zmax=1, xgap=4, ygap=4, showscale=False,
        colorscale=[[0, "#7f1d1d"], [0.5, "#78350f"], [1, "#065f46"]],
        textfont=dict(color="#fff", size=12),
    ))
    fig.update_layout(**PLOT_LAYOUT, height=90 + 56 * len(y))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return fig


def render_result(res: dict, key: str = "main") -> None:
    ui.md(ui.result_card(res))
    with st.container(key=f"actions_{key}", horizontal=True, gap="small"):
        if key == "main":
            st.button("New question", icon=":material/add:", on_click=_new_question, key=f"new_{key}")
        st.download_button("HTML report", export.to_html(res), export.filename(res, "html"), "text/html",
                           icon=":material/description:", key=f"html_{key}")
        st.download_button("JSON", export.to_json(res), export.filename(res, "json"), "application/json",
                           icon=":material/data_object:", key=f"json_{key}")
        ui.md(ui.run_meta(res))
    with st.expander("See how VeriLens decided"):
        ui.md(ui.signals_card(res))
        t1, t2, t3, t4 = st.tabs(["Samples", "Fact-checks", "Matrix", "Raw"])
        with t1:
            ui.md(ui.samples_grid(res))
        with t2:
            ui.md(ui.cove_card(res))
        with t3:
            st.caption("Red = the model could not repeat this sentence.")
            st.plotly_chart(heatmap(res), width="stretch", config={"displayModeBar": False}, key=f"hm_{key}")
            for i, s in enumerate(res["sentences"], 1):
                st.markdown(f"<span style='color:#8b91a5'>S{i}</span> &nbsp;{ui.esc(s['text'])}",
                            unsafe_allow_html=True)
        with t4:
            st.json(res, expanded=False)


def recent_checks() -> None:
    entries = history.recent(5)
    if not entries:
        return
    with st.container(key="recent"):
        head_l, head_r = st.columns([1, 1], vertical_alignment="center")
        head_l.markdown('<div class="vl-label" style="margin:0">Recent checks</div>', unsafe_allow_html=True)
        with head_r, st.container(horizontal=True, horizontal_alignment="right"):
            if st.button("Clear", key="clear_history", type="tertiary"):
                history.clear()
                st.rerun()
        for e in entries:
            label = f"{STATUS_DOT.get(e['status'], '●')}  {e['question'][:90]}  :gray[{e['final'] * 100:.0f}%]"
            st.button(label, key=f"h_{e['id']}", on_click=_open_entry, args=(e,), width="stretch")


# --------------------------------------------------------------- analyze
if page == "Analyze":
    with st.container(key="narrow"):
        hero_slot = st.empty()
        if not st.session_state.result:
            with hero_slot.container():
                ui.md(ui.home_hero())
        submitted = False
        if not connected:
            if not st.session_state.result:
                connect_card()
        else:
            with st.container(key="ask"):
                with st.form("ask_form", border=False):
                    c_input, c_button = st.columns([5, 1.25], vertical_alignment="bottom", gap="small")
                    with c_input:
                        st.text_input("Question", key="question", label_visibility="collapsed",
                                      placeholder="Ask anything, e.g. Who wrote the Hindi novel Raag Darbari?")
                    with c_button:
                        submitted = st.form_submit_button("Analyze", type="primary", width="stretch")

        try_slot = st.empty()
        chips_slot = st.empty()
        if not st.session_state.result and connected:
            try_slot.markdown('<div class="vl-try">Try an example</div>', unsafe_allow_html=True)
            with chips_slot.container(key="chips", horizontal=True, horizontal_alignment="center", gap="small"):
                for i, (label, q) in enumerate(EXAMPLES):
                    st.button(label, key=f"chip_{i}", on_click=_use_example, args=(q,))

        run_now = connected and (submitted or st.session_state.auto_run)
        st.session_state.auto_run = False
        if run_now:
            question = st.session_state.question.strip()
            if not question:
                st.warning("Type a question first.")
            else:
                icons = {"answer": "✍️", "sample": "🎲", "check": "🔎", "verify": "🧪", "calibrate": "🎯"}
                with st.status("Checking the answer…", expanded=True) as status:
                    try:
                        result = run_detection(
                            get_llm(api_key), question, cfg, calibrator=active_calibrator,
                            progress=lambda stage, msg: st.write(f"{icons.get(stage, '•')}  {msg}"),
                        )
                        status.update(label=f"Checked in {result['elapsed']:.1f}s", state="complete",
                                      expanded=False)
                        st.session_state.result = history.add(result)
                        hero_slot.empty()
                        try_slot.empty()
                        chips_slot.empty()
                    except Exception as exc:  # noqa: BLE001
                        status.update(label="Something went wrong", state="error", expanded=True)
                        st.error(friendly_error(exc))

        if st.session_state.result:
            render_result(st.session_state.result)
        else:
            recent_checks()
            ui.md(ui.footer())


# ----------------------------------------------------------------- batch
def _load_batch_sample() -> None:
    picks = [q for q in load_dataset() if q["id"] in ("c01", "c05", "o01", "o02", "f01")]
    st.session_state.batch_text = "\n".join(f"{q['question']} || {q['reference']}" for q in picks)


if page == "Batch":
    ui.md(ui.section("Batch check", f"Up to {MAX_QUESTIONS} questions at once"))
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.text_area("Questions", key="batch_text", height=210, label_visibility="collapsed",
                     placeholder="One question per line\n\nWhat is the capital of Australia? || Canberra\n"
                                 "Who wrote Raag Darbari?")
        upload = st.file_uploader("Or upload CSV", type=["csv"],
                                  help="Columns: question, and optionally reference. "
                                       "Add a reference answer after || to also measure accuracy.")
    items = parse_csv(upload.getvalue()) if upload else parse_text(st.session_state.batch_text)
    truncated = len(items) > MAX_QUESTIONS
    items = items[:MAX_QUESTIONS]
    with right:
        b_samples = st.slider("Samples per question", 2, 6, min(n_samples, 3), key="batch_samples")
        n_ref = sum(1 for i in items if i.get("reference"))
        calls = len(items) * (2 * b_samples + 4) + n_ref
        ui.md(ui.batch_estimate(len(items), n_ref, calls, truncated, MAX_QUESTIONS))
        with st.container(horizontal=True, gap="small"):
            run_batch_clicked = st.button("Run batch", type="primary", disabled=not (connected and items),
                                          icon=":material/play_arrow:")
            st.button("Load examples", on_click=_load_batch_sample, icon=":material/playlist_add:")
        if not connected:
            st.caption("Connect an API key first (Analyze page).")

    if run_batch_clicked:
        bar = st.progress(0.0, text="Starting…")
        b_cfg = DetectionConfig(generator=generator, judge=judge, n_samples=b_samples, weights=weights,
                                low=cfg.low, high=cfg.high)
        rows = run_batch(get_llm(api_key), b_cfg, items, calibrator=active_calibrator,
                         progress=lambda i, n, q: bar.progress(i / n, text=f"{i}/{n} · {q[:80]}" if q else "Done"))
        bar.empty()
        for r in rows:
            if r.get("result"):
                r["result"] = history.add(r["result"])
        st.session_state.batch_rows = rows

    rows = st.session_state.batch_rows
    if rows:
        s = summary(rows)
        ui.md(ui.section("Results"))
        cols = st.columns(4, gap="small")
        with cols[0]:
            ui.md(ui.metric("Checked", f"{s['done']}/{s['n']}",
                            f"{s['errors']} failed" if s["errors"] else "all done"))
        with cols[1]:
            ui.md(ui.metric("Reliable", str(s["by_status"]["reliable"]),
                            f"{s['by_status']['uncertain']} uncertain",
                            "#34d399"))
        with cols[2]:
            ui.md(ui.metric("Flagged", str(s["by_status"]["hallucination"]), "likely made up", "#f87171"))
        with cols[3]:
            if s["accuracy"] is not None:
                ui.md(ui.metric("Accuracy", f"{s['accuracy'] * 100:.0f}%", f"{s['graded']} graded", "#a78bfa"))
            else:
                mc = s["mean_confidence"]
                ui.md(ui.metric("Avg confidence", f"{mc * 100:.0f}%" if mc is not None else "–", "", "#a78bfa"))

        table = pd.DataFrame([{
            "Status": ui.STATUS.get(r["status"], {"label": "Error"})["label"] if r["status"] != "error" else "Error",
            "Question": r["question"],
            "Answer": r.get("answer") or r.get("error") or "",
            "Confidence": r.get("confidence"),
            "Model claims": r.get("verbalized"),
            "Reference": r.get("reference") or "",
            "Correct": {True: "✅", False: "❌"}.get(r.get("correct"), ""),
        } for r in rows])
        if not any(r.get("reference") for r in rows):
            table = table.drop(columns=["Reference", "Correct"])
        pct = dict(format="%.0f%%", min_value=0, max_value=100)
        score_cols = ["Confidence", "Model claims"]
        shown = table.assign(**{c: table[c].astype(float) * 100 for c in score_cols})
        st.dataframe(shown, hide_index=True, width="stretch", column_config={
            "Question": st.column_config.TextColumn(width="medium"),
            "Answer": st.column_config.TextColumn(width="large"),
            "Confidence": st.column_config.ProgressColumn(**pct),
            "Model claims": st.column_config.ProgressColumn(**pct),
        })
        st.download_button("Download CSV", table.to_csv(index=False), "verilens-batch.csv", "text/csv",
                           icon=":material/download:")

        opened = [r for r in rows if r.get("result")]
        if opened:
            ui.md(ui.section("Details"))
            pick = st.selectbox("Question", range(len(opened)), label_visibility="collapsed",
                                format_func=lambda i: opened[i]["question"])
            render_result(opened[pick]["result"], key=f"batch_{pick}")


# ------------------------------------------------------------ evaluation
def reliability_figure(report: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                             line=dict(color="rgba(255,255,255,0.35)", dash="dash", width=1.5)))
    for name in ["Verbalized confidence", "Heuristic combination", "Learned calibrator (5-fold CV)"]:
        bins = report["methods"][name]["reliability"]
        fig.add_trace(go.Scatter(
            x=[b["confidence"] for b in bins], y=[b["accuracy"] for b in bins], mode="lines+markers",
            name=SHORT_NAMES[name],
            line=dict(color=METHOD_COLORS[name], width=2.5),
            marker=dict(size=[7 + 2 * b["count"] ** 0.5 for b in bins], line=dict(width=0)),
            hovertemplate="confidence %{x:.2f}<br>accuracy %{y:.2f}<br>%{customdata} questions<extra>" + name + "</extra>",
            customdata=[b["count"] for b in bins],
        ))
    fig.update_layout(**{**PLOT_LAYOUT, "legend": dict(x=0.02, y=0.98, xanchor="left", yanchor="top",
                                                       bgcolor="rgba(7,9,15,0.75)", font=dict(size=11))},
                      height=400)
    fig.update_xaxes(title="Confidence", range=[-0.02, 1.02], **GRID)
    fig.update_yaxes(title="Actual accuracy", range=[-0.02, 1.05], **GRID)
    return fig


def comparison_figure(report: dict) -> go.Figure:
    names = list(report["methods"])
    au = [report["methods"][n]["auroc"] or 0 for n in names]
    ec = [report["methods"][n]["ece"] for n in names]
    short = [SHORT_NAMES[n] for n in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=short, y=au, name="AUROC ↑", marker_color="#8b5cf6",
                         text=[f"{v:.2f}" for v in au], textposition="outside"))
    fig.add_trace(go.Bar(x=short, y=ec, name="ECE ↓", marker_color="#22d3ee",
                         text=[f"{v:.2f}" for v in ec], textposition="outside"))
    fig.update_layout(**PLOT_LAYOUT, height=400, barmode="group", bargap=0.3)
    fig.update_yaxes(range=[0, 1.15], **GRID)
    fig.update_xaxes(tickangle=0, **GRID)
    return fig


def distribution_figure(rows: list[dict]) -> go.Figure:
    fig = go.Figure()
    for correct, name, color in [(True, "Correct", "#34d399"), (False, "Wrong", "#f87171")]:
        sub = [r for r in rows if r["correct"] == correct]
        for key, label in [("verbalized", "Model claims"), ("calibrated", "VeriLens")]:
            fig.add_trace(go.Box(
                y=[r[key] for r in sub], x=[label] * len(sub), name=name, marker_color=color,
                boxpoints="all", jitter=0.45, pointpos=0, line=dict(width=1.5), fillcolor=color + "22",
                legendgroup=name, showlegend=key == "verbalized",
                hovertext=[r["question"] for r in sub], hoverinfo="y+text",
            ))
    fig.update_layout(**PLOT_LAYOUT, height=380, boxmode="group")
    fig.update_yaxes(title="Confidence", range=[-0.05, 1.08], **GRID)
    return fig


if page == "Evaluation":
    report = load_report()
    if not report:
        ui.md(ui.empty_state("No evaluation yet", "Run it once to see the results here.", "python evaluate.py"))
    else:
        m = report["methods"]
        learned, verbal = m["Learned calibrator (5-fold CV)"], m["Verbalized confidence"]
        ui.md(ui.section("Evaluation", f"{report['n']} labelled questions · {report['generator']}"))

        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            ui.md(ui.metric("Model accuracy", f"{report['accuracy'] * 100:.0f}%",
                            f"{sum(r['correct'] for r in report['rows'])} / {report['n']} correct"))
        with c2:
            ui.md(ui.metric("AUROC ↑", f"{learned['auroc'] or 0:.2f}", f"baseline <b>{verbal['auroc'] or 0:.2f}</b>", "#a78bfa"))
        with c3:
            ui.md(ui.metric("ECE ↓", f"{learned['ece']:.2f}", f"baseline <b>{verbal['ece']:.2f}</b>", "#22d3ee"))
        with c4:
            ui.md(ui.metric("Brier ↓", f"{learned['brier']:.2f}", f"baseline <b>{verbal['brier']:.2f}</b>", "#34d399"))

        obscure = report["by_category"].get("obscure")
        if obscure:
            ui.md(ui.key_finding(obscure))

        st.write("")
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            ui.md(ui.chart_title("Reliability", "closer to the dashed line is better"))
            st.plotly_chart(reliability_figure(report), width="stretch", config={"displayModeBar": False})
        with g2:
            ui.md(ui.chart_title("Method comparison"))
            st.plotly_chart(comparison_figure(report), width="stretch", config={"displayModeBar": False})

        g3, g4 = st.columns([1.1, 1], gap="medium")
        with g3:
            ui.md(ui.chart_title("Correct vs wrong answers"))
            st.plotly_chart(distribution_figure(report["rows"]), width="stretch", config={"displayModeBar": False})
        with g4:
            ui.md(ui.chart_title("By question type"))
            cat_df = pd.DataFrame([
                {"Type": v["label"], "N": v["n"], "Accuracy": v["accuracy"] * 100,
                 "Model claims": v["mean_verbalized"] * 100, "VeriLens": v["mean_calibrated"] * 100}
                for v in report["by_category"].values()])
            whole = st.column_config.NumberColumn(format="%.0f%%")
            st.dataframe(cat_df, hide_index=True, width="stretch", column_config={
                "N": st.column_config.NumberColumn(width=40),
                "Accuracy": whole, "Model claims": whole, "VeriLens": whole})
            cal = report["calibrator"]
            letters = {"consistency": "C", "verification": "V", "verbalized": "P"}
            wtxt = " + ".join(f"{w:.2f}·{letters.get(f, f)}" for w, f in zip(cal["weights"], cal["features"]))
            ui.md(ui.chart_title("Learned weights"))
            ui.md(f'<div class="vl-formula">P(correct) = σ({wtxt} {cal["bias"]:+.2f})</div>')

        ui.md(ui.section("All questions"))
        df = pd.DataFrame(report["rows"])
        df["Correct"] = df["correct"].map({True: "✅", False: "❌"})
        df = df.assign(verbalized=df["verbalized"] * 100, calibrated=df["calibrated"] * 100)
        df["Type"] = df["category"].map(CATEGORY_LABELS)
        table = df[["Type", "question", "answer", "Correct", "verbalized", "calibrated"]]
        table.columns = ["Type", "Question", "Model answer", "Correct", "Model claims", "VeriLens"]
        pct = dict(format="%.0f%%", min_value=0, max_value=100)
        st.dataframe(table, hide_index=True, width="stretch", height=420, column_config={
            "Question": st.column_config.TextColumn(width="medium"),
            "Model answer": st.column_config.TextColumn(width="large"),
            "Model claims": st.column_config.ProgressColumn(**pct),
            "VeriLens": st.column_config.ProgressColumn(**pct),
        })
        full = pd.DataFrame(report["rows"])
        with st.container(horizontal=True, gap="small"):
            st.download_button("CSV", full.to_csv(index=False), "verilens-evaluation.csv", "text/csv",
                               icon=":material/download:")
            st.download_button("JSON", export.to_json(report), "verilens-eval-report.json",
                               "application/json", icon=":material/data_object:")

    with st.expander("Re-run evaluation"):
        st.caption(f"{len(load_dataset())} questions · about 5–15 minutes · resumes if interrupted")
        fresh = st.checkbox("Start from scratch")
        if st.button("Run evaluation", disabled=not connected):
            bar = st.progress(0.0, text="Starting…")
            eval_cfg = DetectionConfig(generator=generator, judge=judge, n_samples=3, weights=weights,
                                       low=cfg.low, high=cfg.high)
            try:
                records = run_evaluation(
                    get_llm(api_key), eval_cfg, load_dataset(), fresh=fresh,
                    progress=lambda i, n, rec: bar.progress(i / n, text=f"{i}/{n} · {rec['question'][:70] if rec else ''}"))
                build_report(records, eval_cfg)
                st.success("Done. The calibrator was retrained.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(friendly_error(exc))


# ---------------------------------------------------------------- method
if page == "Method":
    ui.md(ui.section("How it works"))
    ui.md(ui.pipeline_diagram())

    ui.md(ui.section("Three signals"))
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        ui.md(ui.signal_card("C", "Consistency", "#22d3ee",
                             "Ask again 4 times. If the facts change, the model is guessing.",
                             "agree = 1 · partial = 0.5 · contradict = 0"))
    with m2:
        ui.md(ui.signal_card("V", "Self-verification", "#60a5fa",
                             "The model fact-checks itself without seeing its own answer.",
                             "consistent = 1 · unclear = 0.5 · inconsistent = 0"))
    with m3:
        ui.md(ui.signal_card("P", "Claimed confidence", "#a78bfa",
                             "What the model says about itself. Usually too high.",
                             "P = confidence / 100"))

    ui.md(ui.section("Calibration"))
    ui.md("""<div class="vl-card"><div class="vl-lead">A score is <b>calibrated</b> when 80% confidence
    means right 80% of the time. A small model learns how much to trust each signal.</div>
    <div class="vl-formula" style="margin-top:14px">P(correct) = σ(w₁·C + w₂·V + w₃·P + b)</div></div>""")

    with st.expander("References"):
        ui.md("""<div class="vl-ref">
        1. Manakul et al. <i>SelfCheckGPT.</i> EMNLP 2023.<br>
        2. Dhuliawala et al. <i>Chain-of-Verification Reduces Hallucination in LLMs.</i> 2023.<br>
        3. Kuhn et al. <i>Semantic Uncertainty.</i> ICLR 2023.<br>
        4. Farquhar et al. <i>Detecting hallucinations using semantic entropy.</i> Nature 2024.<br>
        5. Guo et al. <i>On Calibration of Modern Neural Networks.</i> ICML 2017.<br>
        6. Xiong et al. <i>Can LLMs Express Their Uncertainty?</i> ICLR 2024.<br>
        7. Kadavath et al. <i>Language Models (Mostly) Know What They Know.</i> 2022.
        </div>""")

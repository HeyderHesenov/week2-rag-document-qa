"""Streamlit demo interfeysi.

    streamlit run app.py

CLI ilə eyni pipeline-ı istifadə edir — burada heç bir ayrıca RAG məntiqi yoxdur.
"""

from __future__ import annotations

import streamlit as st

from rag.config import ConfigError, Settings
from rag.pipeline import REASON_LABELS, RagPipeline

st.set_page_config(page_title="Sənədlərinlə Danış", page_icon="📚", layout="centered")


# max_entries: slider-lər sürüşdürüldükcə hər kombinasiya üçün yeni
# pipeline (və Chroma klienti) yaranmasın deyə keş məhdudlaşdırılıb.
@st.cache_resource(show_spinner=False, max_entries=8)
def get_pipeline(k: int, threshold: float) -> RagPipeline:
    """Pipeline parametrlərə görə keşlənir — hər sualda yenidən qurulmur."""
    settings = Settings.load(top_k=k, relevance_threshold=threshold)
    return RagPipeline(settings)


st.title("📚 Sənədlərinlə Danış")
st.caption(
    "Sənəd toplusu üzərində mənbə istinadlı sual-cavab. "
    "Cavab sənədlərdə yoxdursa, sistem uydurmaq əvəzinə bunu açıq deyir."
)

with st.sidebar:
    st.header("Parametrlər")
    top_k = st.slider(
        "Çəkilən chunk sayı (k)", min_value=1, max_value=10, value=4,
        help="Sual üçün vektor bazasından neçə ən oxşar chunk götürülsün.",
    )
    threshold = st.slider(
        "Relevantlıq astanası", min_value=0.0, max_value=0.9, value=0.42, step=0.01,
        help=(
            "Ən yüksək oxşarlıq bu dəyərdən aşağıdırsa, LLM ümumiyyətlə "
            "çağırılmır və sistem dərhal imtina edir (anti-hallüsinasiya qapısı). "
            "Hibrid rejimdə güclü leksik dəstəyi olan chunk-lar bir qədər aşağı "
            "balla da qəbul edilir."
        ),
    )
    # Retrieval diaqnostikası son istifadəçi üçün deyil. Sükutla söndürülü
    # saxlanılır: imtina cavabında "kifayət etməyən" namizədləri göstərmək
    # istifadəçini çaşdırır (bax CP6).
    show_diagnostics = st.toggle(
        "Diaqnostika rejimi",
        value=False,
        help="Çəkilən chunk-ları, oxşarlıq/leksik balları və grounding detallarını göstərir.",
    )

    st.divider()
    try:
        pipeline = get_pipeline(top_k, threshold)
        chunk_count = pipeline.store.count()
        st.metric("İndeksdəki chunk sayı", chunk_count)
        st.caption(
            f"Model: `{pipeline.settings.llm_model}`  \n"
            f"Embedding: `{pipeline.settings.embedding_model}`"
        )
        if chunk_count == 0:
            st.warning(
                "İndeks boşdur. Terminalda işlədin:\n\n"
                "`python -m rag.cli ingest --path data/ --reset`"
            )
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()

    if st.button("Söhbəti təmizlə", use_container_width=True):
        st.session_state.history = []
        st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []


def render_answer(answer, diagnostics: bool = False) -> None:
    if answer.refused:
        st.warning(answer.text)
        st.caption(f"Status: {REASON_LABELS.get(answer.reason, answer.reason)}")
    else:
        st.markdown(answer.text)
        if answer.cited_chunks:
            st.caption("Mənbələr: " + " · ".join(
                f"[{c.label}] {c.source}" + (f" (səh. {c.page})" if c.page else "")
                for c in answer.cited_chunks
            ))
        if answer.regenerated:
            st.caption("Cavab yoxlanışdan keçmədiyi üçün bir dəfə yenidən istənilib.")

    if not diagnostics:
        return

    if answer.invalid_citations:
        st.error(
            "Model kontekstdə olmayan "
            f"{answer.invalid_citations} nömrəli mənbəyə istinad etdi."
        )
    if answer.unsupported_claims:
        st.error(f"Mənbə ilə təsdiqlənməyən iddia: {answer.unsupported_claims}")
    if answer.grounding_detail:
        st.caption(f"Grounding: {answer.grounding_detail}")

    if answer.chunks:
        with st.expander(
            f"Çəkilən {len(answer.chunks)} chunk "
            f"(oxşarlıq: {answer.top_score:.2f}, leksik: {answer.top_lexical:.2f}, "
            f"astana: {answer.threshold:.2f})"
        ):
            for chunk in answer.chunks:
                used = "istifadə edilib" if chunk.label in answer.cited_labels else "istifadə edilməyib"
                rescued = " · leksik dəstəklə qəbul edilib" if chunk.label in answer.rescued_labels else ""
                st.markdown(f"**{chunk.citation()}** — _{used}{rescued}_")
                st.text(chunk.text)
                st.divider()


for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        render_answer(entry["answer"], diagnostics=show_diagnostics)

question = st.chat_input("Sənədlər haqqında sual verin...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Sənədlər axtarılır..."):
                answer = pipeline.ask(question, k=top_k)
        except Exception as exc:
            st.error(f"Sorğu icra edilə bilmədi: {type(exc).__name__}: {exc}")
            answer = None
        else:
            render_answer(answer, diagnostics=show_diagnostics)
    if answer is not None:
        st.session_state.history.append({"question": question, "answer": answer})

"""
Interface Streamlit pour le Study Guide Generator.
Permet l'upload de PDF, la pose de questions, le résumé, les concepts-clés,
les flashcards et le quiz.
"""

from pathlib import Path

import streamlit as st

from rag_pipeline import (
    charger_et_indexer_pdfs,
    get_answer,
    extraire_texte_vectorstore,
    generate_summary,
    generate_concepts,
    generate_flashcards,
    generate_quiz,
    journal,
)

DOSSIER_DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="AI Study Guide Generator", page_icon="📘")
st.title("AI Study Guide Generator")
st.markdown(
    "Téléchargez vos cours au format PDF, posez des questions et obtenez "
    "des réponses basées uniquement sur le contenu de vos documents."
)

# ---------------------------------------------------------------------------
# Upload de PDF
# ---------------------------------------------------------------------------
fichier_upload = st.file_uploader(
    "Choisissez un fichier PDF", type="pdf", accept_multiple_files=False,
)

if fichier_upload is not None and fichier_upload.name != st.session_state.get("dernier_fichier"):
    st.session_state.dernier_fichier = fichier_upload.name
    chemin_pdf = DOSSIER_DATA / fichier_upload.name
    with open(chemin_pdf, "wb") as buf:
        buf.write(fichier_upload.getvalue())
    st.success(f"  Fichier « {fichier_upload.name} » sauvegardé dans data/")
    for key in ["resume", "concepts", "flashcards", "quiz", "quiz_reponses", "texte_brut"]:
        st.session_state.pop(key, None)
    try:
        st.session_state.vectorstore = charger_et_indexer_pdfs()
        st.info(" Index FAISS reconstruit avec le nouveau fichier.")
    except Exception as e:
        journal.error("Erreur lors de l'indexation : %s", e)
        st.error(f"Erreur lors de l'indexation : {e}")
        st.session_state.vectorstore = None

# ---------------------------------------------------------------------------
# Construction / réutilisation de l'index FAISS
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state or st.session_state.vectorstore is None:
    try:
        st.session_state.vectorstore = charger_et_indexer_pdfs()
        st.info(" Index FAISS construit avec succès.")
        for key in ["resume", "concepts", "flashcards", "quiz", "quiz_reponses", "texte_brut"]:
            st.session_state.pop(key, None)
    except FileNotFoundError as e:
        st.warning(str(e))
        st.session_state.vectorstore = None
    except Exception as e:
        journal.error("Erreur lors de l'indexation : %s", e)
        st.error(f"Erreur lors de l'indexation : {e}")
        st.session_state.vectorstore = None

# ---------------------------------------------------------------------------
# Extraire le texte brut depuis l'index FAISS (une seule fois)
# ---------------------------------------------------------------------------
if st.session_state.get("vectorstore") is not None and "texte_brut" not in st.session_state:
    st.session_state.texte_brut = extraire_texte_vectorstore(st.session_state.vectorstore)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_qa, tab_resume, tab_concepts, tab_flashcards, tab_quiz = st.tabs(
    ["Q&A", "Résumé", "Concepts-clés", "Flashcards", "Quiz"]
)

# ── Q&A Tab ──────────────────────────────────────────────────────────────
with tab_qa:
    question = st.text_input("Posez votre question sur le cours :")

    if st.button("Ask") and question:
        if st.session_state.vectorstore is None:
            st.error("Aucun index disponible. Veuillez d'abord uploader un PDF.")
        else:
            with st.spinner("Recherche dans les documents..."):
                try:
                    resultat = get_answer(question, st.session_state.vectorstore)
                    st.markdown("### Réponse")
                    st.write(resultat["answer"])
                    if resultat["sources"]:
                        st.markdown("### Sources utilisées")
                        for src in resultat["sources"]:
                            st.write(f"- {src['file']} (page {src['page']})")
                except Exception as e:
                    journal.error("Erreur lors de la génération de la réponse : %s", e)
                    st.error(f"Erreur lors de la génération de la réponse : {e}")

# ── Résumé Tab ───────────────────────────────────────────────────────────
with tab_resume:
    if st.session_state.get("vectorstore") is None:
        st.warning("Veuillez d'abord uploader un PDF.")
    else:
        if st.button("Générer le résumé"):
            with st.spinner("Génération du résumé..."):
                texte = st.session_state.get("texte_brut", "")
                if texte:
                    st.session_state.resume = generate_summary(texte)
                else:
                    st.error("Aucun texte disponible.")
        if st.session_state.get("resume"):
            st.markdown(st.session_state.resume)

# ── Concepts-clés Tab ────────────────────────────────────────────────────
with tab_concepts:
    if st.session_state.get("vectorstore") is None:
        st.warning("Veuillez d'abord uploader un PDF.")
    else:
        if st.button("Extraire les concepts-clés"):
            with st.spinner("Extraction des concepts..."):
                texte = st.session_state.get("texte_brut", "")
                if texte:
                    st.session_state.concepts = generate_concepts(texte)
                else:
                    st.error("Aucun texte disponible.")
        if st.session_state.get("concepts"):
            st.markdown(st.session_state.concepts)

# ── Flashcards Tab ───────────────────────────────────────────────────────
with tab_flashcards:
    if st.session_state.get("vectorstore") is None:
        st.warning("Veuillez d'abord uploader un PDF.")
    else:
        if st.button("Générer les flashcards"):
            with st.spinner("Génération des flashcards..."):
                texte = st.session_state.get("texte_brut", "")
                if texte:
                    st.session_state.flashcards = generate_flashcards(texte)
                else:
                    st.error("Aucun texte disponible.")
        if st.session_state.get("flashcards"):
            for i, fiche in enumerate(st.session_state.flashcards):
                with st.expander(f"Flashcard {i+1} : {fiche.get('question', '')}"):
                    st.write(fiche.get("answer", ""))

# ── Quiz Tab ─────────────────────────────────────────────────────────────
with tab_quiz:
    if st.session_state.get("vectorstore") is None:
        st.warning("Veuillez d'abord uploader un PDF.")
    else:
        if st.button("Générer le quiz"):
            with st.spinner("Génération du quiz..."):
                texte = st.session_state.get("texte_brut", "")
                if texte:
                    st.session_state.quiz = generate_quiz(texte)
                else:
                    st.error("Aucun texte disponible.")

        if st.session_state.get("quiz"):
            questions = st.session_state.quiz
            for i, q in enumerate(questions):
                st.markdown(f"**Q{i+1} : {q['question']}**")
                st.radio(
                    f"Q{i+1}", q["options"], key=f"quiz_{i}", index=None,
                    label_visibility="collapsed",
                )
                st.divider()

            if st.button("Soumettre"):
                score = 0
                total = len(questions)
                corrections = []
                for i, q in enumerate(questions):
                    choix = st.session_state.get(f"quiz_{i}")
                    correct = choix == q["answer"]
                    if correct:
                        score += 1
                    corrections.append({
                        "question": q["question"],
                        "choix": choix,
                        "correct": q["answer"],
                        "est_correct": correct,
                    })
                st.success(f"Score : {score}/{total}")
                for c in corrections:
                    if c["est_correct"]:
                        st.info(f"✅ {c['question']} — Réponse : {c['correct']}")
                    else:
                        st.error(f"❌ {c['question']} — Votre choix : {c['choix']} | Correct : {c['correct']}")

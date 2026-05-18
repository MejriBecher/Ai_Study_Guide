"""
Pipeline RAG pour le Study Guide Generator.
Charge les PDFs, les découpe en chunks, les vectorise, et répond aux questions.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3
NOM_MODELE = "llama-3.3-70b-versatile"
MODELE_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
DOSSIER_DATA = Path(__file__).parent / "data"

# ---------------------------------------------------------------------------
# Journalisation
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
journal = logging.getLogger(__name__)
journal.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Initialisation unique des composants coûteux
# ---------------------------------------------------------------------------
_embeddings = HuggingFaceEmbeddings(model_name=MODELE_EMBEDDING)

_llm = ChatGroq(
    model=NOM_MODELE,
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

_template_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tu es un assistant pédagogique spécialisé dans les documents de cours. "
        "Réponds UNIQUEMENT à partir du contexte fourni ci-dessous. "
        "Si la réponse ne se trouve pas dans le contexte, dis clairement "
        "« Je n'ai pas trouvé cette information dans les documents fournis. » "
        "Ne fabrique jamais de réponse. "
        "Cite toujours les sources (nom du fichier et numéro de page) à la fin de ta réponse.\n\n"
        "Contexte :\n{contexte}",
    ),
    ("human", "{question}"),
])


def charger_et_indexer_pdfs(chemins_pdfs: list[Path] | None = None) -> FAISS:
    """
    Charge les PDFs spécifiés (ou tous ceux du dossier data/ si aucun chemin fourni),
    les découpe en chunks, les vectorise et retourne un index FAISS.
    """
    if chemins_pdfs is None:
        pdfs = list(DOSSIER_DATA.glob("*.pdf"))
    else:
        pdfs = chemins_pdfs

    if not pdfs:
        journal.warning("Aucun PDF trouvé dans %s", DOSSIER_DATA)
        raise FileNotFoundError(f"Aucun fichier PDF dans {DOSSIER_DATA}")

    journal.info(" Chargement de %d PDF(s) depuis %s", len(pdfs), DOSSIER_DATA)
    documents: List[Document] = []
    for chemin in pdfs:
        chargeur = PyPDFLoader(str(chemin))
        try:
            docs = chargeur.load()
        except Exception as e:
            journal.warning("  ⚠ %s ignoré : %s", chemin.name, e)
            continue
        for doc in docs:
            doc.metadata["source"] = chemin.name
        documents.extend(docs)
        journal.info("  → %s : %d page(s)", chemin.name, len(docs))

    journal.info(
        " Découpage en chunks (taille=%d, recouvrement=%d)...",
        CHUNK_SIZE, CHUNK_OVERLAP,
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    journal.info("  → %d chunks générés", len(chunks))

    journal.info(" Calcul des embeddings et construction de l'index FAISS...")
    vectorstore = FAISS.from_documents(chunks, _embeddings)
    journal.info(" Index FAISS prêt (%d vecteurs)", vectorstore.index.ntotal)

    return vectorstore


def get_answer(question: str, vectorstore: FAISS) -> Dict[str, list]:
    """
    Pose une question au moteur RAG.

    Paramètres
    ----------
    question : str
        La question de l'étudiant.
    vectorstore : FAISS
        Index FAISS déjà construit via charger_et_indexer_pdfs().

    Retourne
    --------
    dict
        {"answer": str, "sources": [{"file": str, "page": int}, ...]}
    """
    journal.info(" Question reçue : « %s »", question)

    journal.info(" Recherche des %d chunks les plus pertinents...", TOP_K)
    retrieveur = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    docs_pertinents = retrieveur.invoke(question)
    journal.info("  → %d document(s) récupéré(s)", len(docs_pertinents))

    # Construction du contexte à partir des documents récupérés
    contexte = "\n\n".join(doc.page_content for doc in docs_pertinents)

    # Formatage du message et appel LLM
    messages = _template_prompt.format_messages(contexte=contexte, question=question)
    journal.info(" Appel à Groq (%s)...", NOM_MODELE)
    reponse = _llm.invoke(messages)
    journal.info(" Réponse reçue avec succès")

    # Extraction des sources (fichier + page) sans doublon
    sources_vues = set()
    sources = []
    for doc in docs_pertinents:
        cle = (doc.metadata.get("source", "inconnu"), doc.metadata.get("page", 0))
        if cle not in sources_vues:
            sources_vues.add(cle)
            sources.append({"file": cle[0], "page": cle[1]})

    return {
        "answer": reponse.content,
        "sources": sources,
    }


def extraire_texte_vectorstore(vectorstore: FAISS) -> str:
    """Extrait le texte brut de tous les chunks d'un index FAISS."""
    docs = list(vectorstore.docstore._dict.values())
    return "\n\n".join(doc.page_content for doc in docs)


def generate_summary(text: str) -> str:
    """Génère un résumé de 5 à 8 phrases du texte fourni."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant pédagogique spécialisé dans la synthèse de documents. "
         "Résume le document ci-dessous en 5 à 8 phrases claires et concises en français."),
        ("human", "{texte}"),
    ])
    messages = prompt.format_messages(texte=text[:10000])
    try:
        reponse = _llm.invoke(messages)
        return reponse.content
    except Exception as e:
        journal.error("Erreur generate_summary : %s", e)
        return "Erreur lors de la génération du résumé."


def generate_concepts(text: str) -> str:
    """Extrait les 5 concepts-clés du texte avec leur définition."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant pédagogique. Extrais les 5 termes les plus importants "
         "du document ci-dessous et donne une définition claire pour chacun en français. "
         "Formate la réponse avec des titres et des descriptions."),
        ("human", "{texte}"),
    ])
    messages = prompt.format_messages(texte=text[:10000])
    try:
        reponse = _llm.invoke(messages)
        return reponse.content
    except Exception as e:
        journal.error("Erreur generate_concepts : %s", e)
        return "Erreur lors de l'extraction des concepts-clés."


def _extraire_json(reponse: str) -> str:
    """Extrait le contenu JSON d'une réponse LLM (supprime les blocs markdown)."""
    reponse = reponse.strip()
    if reponse.startswith("```"):
        debut = reponse.find("\n")
        if debut != -1:
            reponse = reponse[debut:].strip()
        fin = reponse.rfind("```")
        if fin != -1:
            reponse = reponse[:fin].strip()
    return reponse


def generate_flashcards(text: str) -> list:
    """Génère 5 flashcards (question/réponse) au format JSON."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant pédagogique. À partir du document ci-dessous, "
         "génère exactement 5 flashcards sous forme de liste JSON. "
         "Chaque flashcard doit avoir les clés 'question' et 'answer'. "
         "Réponds UNIQUEMENT avec le JSON, sans texte avant ni après.\n"
         "Format attendu :\n"
         '[{{"question": "...", "answer": "..."}}, ...]'),
        ("human", "{texte}"),
    ])
    messages = prompt.format_messages(texte=text[:10000])
    try:
        reponse = _llm.invoke(messages)
        nettoye = _extraire_json(reponse.content)
        data = json.loads(nettoye)
        if isinstance(data, list) and len(data) == 5:
            resultat = []
            for item in data:
                q = item["question"] if "question" in item else item.get("front", "")
                a = item["answer"] if "answer" in item else item.get("back", "")
                resultat.append({"question": q, "answer": a})
            return resultat
        journal.warning("generate_flashcards : format inattendu (%d éléments)", len(data))
        return []
    except Exception as e:
        journal.error("Erreur generate_flashcards : %s", e)
        return []


def generate_quiz(text: str) -> list:
    """Génère 5 QCM (4 options chacun) au format JSON."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assistant pédagogique. À partir du document ci-dessous, "
         "génère exactement 5 questions à choix multiples sous forme de liste JSON. "
         "Chaque question doit avoir les clés 'question', 'options' (liste de 4 choix), "
         "et 'answer' (le choix correct, ex: 'A) ...'). "
         "Réponds UNIQUEMENT avec le JSON, sans texte avant ni après.\n"
         "Format attendu :\n"
         '[{{"question": "...", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], '
         '"answer": "A) ..."}}, ...]'),
        ("human", "{texte}"),
    ])
    messages = prompt.format_messages(texte=text[:10000])
    try:
        reponse = _llm.invoke(messages)
        nettoye = _extraire_json(reponse.content)
        data = json.loads(nettoye)
        if isinstance(data, list) and len(data) == 5:
            return data
        journal.warning("generate_quiz : format inattendu (%d éléments)", len(data))
        return []
    except Exception as e:
        journal.error("Erreur generate_quiz : %s", e)
        return []

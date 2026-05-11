# PROJECT MAP — AI Study Guide Generator

## [TECH_STACK]

| Paquet | Version | Rôle |
|---|---|---|
| `langchain` | 1.2.18 | Orchestration RAG |
| `langchain-core` | 1.4.0 | Types et abstractions de base |
| `langchain-community` | 0.4.1 | PyPDFLoader, FAISS wrapper |
| `langchain-text-splitters` | 1.1.2 | RecursiveCharacterTextSplitter |
| `langchain-huggingface` | 1.2.2 | HuggingFaceEmbeddings |
| `langchain-groq` | 1.1.2 | ChatGroq (llama-3.3-70b-versatile) |
| `faiss-cpu` | 1.13.2 | Index vectoriel |
| `sentence-transformers` | 5.4.1 | Embeddings local (all-MiniLM-L6-v2) |
| `pypdf` | 6.11.0 | Lecture PDF |
| `python-dotenv` | 1.2.2 | Chargement de GROQ_API_KEY |
| `streamlit` | 1.57.0 | Interface utilisateur |

## [SYSTEM_FLOW]

```
[Upload PDF] → sauvegarde dans data/
  → PyPDFLoader lit toutes les pages
  → RecursiveCharacterTextSplitter (CHUNK_SIZE=800, CHUNK_OVERLAP=150)
  → HuggingFaceEmbeddings (all-MiniLM-L6-v2)
  → FAISS index (stocké dans st.session_state.vectorstore)
      ↓
[Texte brut extrait de l'index FAISS] → st.session_state.texte_brut
      ↓
┌─────────────────────────────────────────────────────────────┐
│  5 onglets (st.tabs)                                        │
│                                                             │
│  Q&A         → get_answer(question, vectorstore)            │
│  Résumé      → generate_summary(texte) → 5–8 phrases       │
│  Concepts    → generate_concepts(texte) → 5 termes clés     │
│  Flashcards  → generate_flashcards(texte) → 5 cartes        │
│  Quiz        → generate_quiz(texte) → 5 QCM + soumission   │
└─────────────────────────────────────────────────────────────┘
```

## [ARCHITECTURE]

```
study_guide_rag/
├── .env                   # GROQ_API_KEY (non commité)
├── .gitignore             # .env, *.pdf dans data/, __pycache__
├── requirements.txt       # Versions épinglées
├── PROJECT_MAP.md         # Ce fichier
├── rag_pipeline.py        # Logique RAG + fonctions d'étude
│   ├── Module level        # _embeddings, _llm, _template_prompt (init unique)
│   ├── charger_et_indexer_pdfs() → FAISS
│   ├── get_answer(question, vectorstore) → {"answer": str, "sources": list}
│   ├── extraire_texte_vectorstore(vectorstore) → str
│   ├── generate_summary(text) → str
│   ├── generate_concepts(text) → str
│   ├── generate_flashcards(text) → list[dict]  # 5 cartes Q/R
│   ├── generate_quiz(text) → list[dict]         # 5 QCM
│   └── _extraire_json(reponse) → str           # helper interne
├── app.py                 # Interface Streamlit (5 onglets)
│   ├── Upload → data/ + rebuild index
│   ├── Session state cache (vectorstore, texte_brut, resume,
│   │   concepts, flashcards, quiz, quiz_reponses)
│   ├── Onglet Q&A      → Ask button → get_answer()
│   ├── Onglet Résumé   → Générer le résumé → generate_summary()
│   ├── Onglet Concepts → Extraire les concepts-clés → generate_concepts()
│   ├── Onglet Flashcards → 5 expanders avec Q/R → generate_flashcards()
│   └── Onglet Quiz     → 5 radios + soumission → generate_quiz()
└── data/                  # PDFs uploadés (ignorés par git)
```

**Règles de séparation :**
- `rag_pipeline.py` ne contient **aucune** référence à Streamlit.
- `app.py` ne contient **aucune** logique RAG (uniquement appel aux fonctions).
- Les embeddings et le LLM sont initialisés une seule fois au niveau module (singleton).
- Les 4 nouvelles fonctions LLM utilisent le même `_llm` que `get_answer()`.

## [ORPHANS & PENDING]

| Élément | Statut | Raison |
|---|---|---|
| Authentification | REPORTÉ | Hors scope — pas de comptes ni sessions persistantes |
| Base de données | REPORTÉ | Hors scope — pas d'historique ni persistance |
| Déploiement (Docker, cloud) | REPORTÉ | Hors scope — `streamlit run app.py` suffit |
| Multi-PDF simultané | TRAITÉ | Tous les PDFs de `data/` sont indexés ensemble |
| Streaming réponse LLM | REPORTÉ | Non requis — réponse complète suffit |

---

**État :** Produit complet avec 5 fonctionnalités d'étude (Q&A, Résumé, Concepts-clés, Flashcards, Quiz).

**Vérification Ask button (2026-05-11) :**
- `st.button("Ask")` présent dans `app.py` (onglet Q&A)
- `get_answer(question, vectorstore)` appelée correctement avec les deux paramètres
- Test d'intégration passé : indexation (592 vecteurs) + question Groq + sources
- Aucune régression détectée.

**Vérification nouvelles fonctionnalités (2026-05-11) :**
- `generate_summary()` → réponse non-vide en français
- `generate_concepts()` → réponse non-vide en français
- `generate_flashcards()` → 5 cartes avec clés `question`/`answer`
- `generate_quiz()` → 5 QCM avec clés `question`/`options`/`answer`
- `extraire_texte_vectorstore()` → texte brut depuis l'index FAISS
- 10/10 tests passés, zéro régression

# SchemeSaarti – AI-Powered Government Scheme Discovery & Eligibility Platform

**An intelligent, personalised and explainable platform that helps Indian citizens discover government welfare schemes based on their personal profiles and eligibility criteria.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)
![NLP](https://img.shields.io/badge/Domain-NLP%20%7C%20Information%20Retrieval-purple)
![FAISS](https://img.shields.io/badge/Search-FAISS-green)
![BM25](https://img.shields.io/badge/Retrieval-BM25-orange)
![Status](https://img.shields.io/badge/Status-Development-yellow)

## Overview

SchemeSaarti is an AI-powered Government Scheme Discovery and Eligibility Platform designed to simplify access to central and state government welfare schemes across India.

India has hundreds of welfare schemes covering education, agriculture, healthcare, housing, pensions, financial assistance and social welfare. However, information about these schemes is distributed across multiple government portals, making it difficult for citizens to identify schemes relevant to their circumstances.

SchemeSaarti addresses this problem through a personalised, natural-language discovery interface. Instead of requiring users to know the name of a scheme or the department offering it, the platform allows them to describe their needs and receive relevant schemes based on their personal profiles.

The system combines **semantic search, keyword-based retrieval and deterministic eligibility rules** to provide relevant, transparent and explainable recommendations.

### Key Project Statistics

| Metric | Details |
|---|---|
| Indexed government schemes | 210 enriched schemes |
| Searchable text chunks | 289 |
| Geographic coverage | 27+ states and union territories |
| Retrieval architecture | Hybrid retrieval |
| Retrieval methods | FAISS + BM25 + eligibility scoring |
| Unit tests | 30, all passing |
| User interface | Streamlit |

## Key Features

### 1. Personalised Government Scheme Discovery

- Natural-language search for government schemes.
- Citizen profile-based personalisation.
- Profile attributes include state, caste category, gender, occupation, annual family income, disability status and age group.
- Profile information is merged with user queries before retrieval.
- Supports discovery across central and state government schemes.

### 2. Hybrid Information Retrieval

The platform combines multiple retrieval techniques to identify relevant schemes.

**Semantic Search – FAISS**

- Uses Sentence Transformers to generate text embeddings.
- Performs semantic similarity search.
- Retrieves schemes based on contextual meaning rather than exact keyword matches.

**Keyword Search – BM25**

- Performs lexical information retrieval.
- Identifies exact keyword matches in scheme descriptions and related text.
- Complements semantic retrieval for specific terms and scheme-related queries.

**Rule-Based Eligibility Scoring**

- Evaluates profile attributes against scheme eligibility information.
- Applies eligibility matching and contradiction penalties.
- Contributes to the final ranking of retrieved schemes.

### 3. Profile-Aware Query Processing

The system combines the citizen's saved profile with the natural-language query before executing retrieval.

For example:

A user with a Rajasthan, ST and Farmer profile searching for:

`Financial assistance`

has their profile context incorporated into the retrieval query.

This helps retrieve schemes relevant to the user's location and circumstances instead of relying only on the generic search phrase.

### 4. Deterministic Income Eligibility Engine

A rule-based income evaluation engine analyses income requirements extracted from scheme information.

It supports Indian currency formats such as:

- ₹2.5 lakh
- Rs. 2,50,000
- 2.5 lakhs

The engine uses three evaluation outcomes:

| Status | Behaviour |
|---|---|
| MATCH | Applies a score boost of ×1.05 |
| NO_MATCH | Applies a score penalty of ×0.5 |
| UNKNOWN / NOT_SPECIFIED | Leaves the score unchanged |

The three-state approach avoids automatically rejecting users when income information is incomplete or cannot be confidently evaluated.

### 5. Category-Conflict Filtering

The platform incorporates explicit category-exclusion rules to prevent conflicting scheme recommendations.

For example:
- An SC-profile user should not receive a scheme exclusively intended for ST beneficiaries.
- An SC-profile user should not receive a scheme exclusively intended for OBC beneficiaries.

These exclusions are applied during the retrieval pipeline to reduce category-mismatched recommendations.

### 6. Explainable Scheme Ranking

SchemeSaarti provides transparency into why a particular scheme was retrieved.

The interface displays information such as:

- Retrieval method.
- Semantic similarity score.
- BM25 score.
- Eligibility score.
- Income eligibility status.
- Final ranking score.
- Matching reasons and relevant tags.

This makes the retrieval process more interpretable and helps users understand the factors influencing recommendations.

### 7. Interactive Streamlit Interface

The application provides:

- Conversational chat interface.
- Citizen profile configuration.
- Scheme cards and detailed information.
- Scheme Explorer.
- Follow-up questions about retrieved schemes.
- Multi-scheme result tracking.
- Side-by-side scheme comparison.
- Retrieval score and income-status indicators.

## System Architecture

The application follows a modular architecture consisting of four major layers.

```text
                 USER LAYER
                      |
             Streamlit Web Interface
                      |
          Citizen Profile + User Query
                      |
                      v
           RETRIEVAL ORCHESTRATION
                      |
          Profile–Query Merging
                      |
               Tag Extraction
                      |
              Metadata Filtering
                      |
          Category-Conflict Filtering
                      |
                      v
             HYBRID RETRIEVAL
                      |
             +--------+--------+
             |                 |
          FAISS               BM25
       Semantic Search    Keyword Search
             |                 |
             +--------+--------+
                      |
                      v
             SCORING & RANKING
                      |
             Eligibility Rules
                      |
              Income Evaluation
                      |
             Final Score Ranking
                      |
                      v
              PRESENTATION LAYER
                      |
                Scheme Cards
                      |
              Why Retrieved Panel
                      |
             Scheme Explorer
                      |
             Scheme Comparison
```

### Retrieval and Scoring

The retrieval pipeline combines semantic similarity, lexical relevance and eligibility signals.

The report documents the following scoring components:

- Eligibility score.
- Semantic similarity score.
- BM25 score.
- Income-based score adjustment.

The main retrieval path combines semantic similarity and normalised BM25 scores, followed by income adjustment. The system also documents a broader weighted scoring formulation:

`Final Score = 0.5 × Eligibility + 0.3 × Similarity + 0.2 × BM25`

The scoring implementation is modular and includes candidate restriction and ranking logic.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Natural Language Processing | Sentence Transformers |
| Semantic Search | FAISS |
| Keyword Retrieval | BM25 |
| Information Retrieval | Hybrid Retrieval |
| Data Processing | Python, JSON |
| Eligibility Processing | Rule-Based Scoring |
| Testing | Python Unit Testing |
| Version Control | Git, GitHub |

## Project Structure

The project is organised into modular components:

```text
SchemeSaarti/
│
├── app.py
│
├── eligibility.py
│
├── hybrid_retriever.py
│
├── metadata_filter.py
│
├── citizen_profile.py
│
├── bm25_retriever.py
│
├── data/
│   ├── faiss_index.index
│   └── chunks.json
│
├── tests/
│
├── README.md
└── requirements.txt
```

**Module Responsibilities**

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit interface, session management, profile handling, query orchestration and result presentation |
| `eligibility.py` | Profile-based eligibility rules and income evaluation |
| `hybrid_retriever.py` | FAISS and BM25 hybrid retrieval |
| `metadata_filter.py` | Tag extraction and metadata-based candidate filtering |
| `citizen_profile.py` | Citizen profile model and profile–query merging |
| `bm25_retriever.py` | BM25 lexical retrieval |
| `data/` | Search index and searchable scheme chunks |

## Dataset and Scheme Processing

The scheme corpus was created through collection, curation, structuring and enrichment.

The processing workflow includes:

1. **Collection:** Gathering central and state government scheme records.
2. **Structuring:** Normalising scheme information into a consistent JSON schema.
3. **Enrichment:** Adding structured eligibility metadata and controlled-vocabulary tags.
4. **Chunking:** Dividing scheme information into searchable text chunks.
5. **Embedding:** Generating Sentence Transformer embeddings.
6. **Indexing:** Storing searchable vectors in FAISS alongside chunk metadata.

Each structured scheme record contains fields such as:

- Scheme name and slug.
- Ministry.
- Description.
- Benefits.
- Eligibility criteria.
- Application process.
- Eligibility metadata.
- Search tags.

The current corpus contains 210 enriched schemes represented by 289 searchable chunks.

## Testing and Validation

The project includes a test suite covering income parsing and eligibility evaluation.

**Testing results:**
- 30 unit tests implemented.
- All 30 tests passing.
- Income parsing tested against Indian currency formats.
- Income MATCH, NO_MATCH and UNKNOWN scenarios validated.
- Category-conflict filtering tested.
- Profile-aware retrieval validated using manual query scenarios.

Manual testing also identified retrieval issues caused by missing profile context. Incorporating profile–query merging helped address these issues.

## Challenges and Engineering Decisions

### Profile Context Was Not Being Used During Retrieval

Initially, saved citizen profile information was not properly incorporated into the search query. This caused irrelevant results for generic searches.

**Solution:** Implemented profile–query merging before retrieval so that location, category and occupation context influence search.

### Incomplete Income Information

Binary eligibility checks could incorrectly reject users when income requirements were ambiguous or partially overlapping.

**Solution:** Introduced MATCH, NO_MATCH and UNKNOWN outcomes to handle uncertain information more safely.

### Category-Mismatched Recommendations

Initial retrieval could return schemes intended exclusively for categories different from the user's profile.

**Solution:** Implemented explicit category-conflict exclusion rules at multiple stages of the pipeline.

### Limited Retrieval Quality with a Single Search Method

Semantic search alone could miss exact keyword matches, while lexical retrieval could fail to capture contextual meaning.

**Solution:** Combined FAISS semantic search, BM25 lexical retrieval and eligibility-based scoring into a hybrid pipeline.

## Current Limitations

The current implementation has several limitations:

- The indexed corpus contains 210 schemes and does not cover the complete national catalogue.
- Scheme information is curated offline and is not synchronised with official government databases.
- The application does not submit government scheme applications.
- The interface is currently English-first.
- The LLM response-generation layer is disabled during the documented development phase (`UI_ONLY_MODE`).
- Retrieval evaluation is based on manual test queries; a labelled relevance benchmark has not yet been established.

The current platform is therefore a scheme discovery and decision-support tool, not an official government eligibility authority.

## Future Enhancements

Potential future improvements include:

- Re-enable Gemini-based natural-language response generation with retrieved-context grounding.
- Expand the scheme corpus across additional states and beneficiary categories.
- Develop a labelled retrieval evaluation dataset using Precision@K and Recall@K.
- Add multilingual support for Hindi and regional Indian languages.
- Integrate official government APIs and data feeds.
- Develop an interactive eligibility calculator.
- Add application document checklists and deadline reminders.
- Build a mobile application and voice-based interface.

## Learning Outcomes

Through this project, I gained practical experience in:

- Designing hybrid information retrieval systems.
- Implementing semantic search using embeddings and FAISS.
- Applying BM25 for lexical retrieval.
- Developing profile-aware retrieval pipelines.
- Building deterministic rule-based eligibility systems.
- Implementing explainable ranking and retrieval transparency.
- Handling incomplete and ambiguous eligibility information.
- Developing interactive applications using Streamlit.
- Writing unit tests and debugging modular Python applications.

## Project Information

**Project:** SchemeSaarti – AI-Powered Government Scheme Discovery & Eligibility Platform

**Domain:** Artificial Intelligence, Natural Language Processing, Information Retrieval and Indian e-Governance

**Organisation:** SURE Trust – Innovation & Entrepreneurship Hub for Educated Rural Youth (IERY)

**Project Mentor:** Rajalakshmi C

**Project Period:** April 2026 – August 2026 (as stated in the project declaration)

**Developer:** Manojkumar Shriniwas Bedke

---

*SchemeSaarti aims to make government welfare information easier to discover through personalised, explainable and accessible information retrieval.*

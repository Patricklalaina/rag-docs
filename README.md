# RAG-Docs API

Ask questions about your own documents. Upload PDF, Markdown or text files; answers come **only** from those documents and cite the passages they use.

*Version française plus bas.*

```mermaid
flowchart LR
  U[Client] -->|POST /documents| A[FastAPI]
  A --> S[Split into chunks<br/>LangChain]
  S --> E[Embeddings<br/>OpenRouter API]
  E --> V[(Neon Postgres<br/>pgvector)]
  U -->|POST /ask| A
  A -->|embed question| E
  E -->|top-k cosine search| V
  V -->|excerpts| P[Prompt + LLM<br/>LangChain → OpenRouter]
  P -->|answer + sources| U
```

## Stack

| Part | Choice | Why |
|---|---|---|
| API | FastAPI | Typed endpoints, OpenAPI docs at `/docs` |
| Orchestration | LangChain (`RecursiveCharacterTextSplitter`, `ChatPromptTemplate \| ChatOpenAI \| StrOutputParser`) | Standard building blocks, swappable LLM |
| Embeddings | OpenRouter `/embeddings`, `nvidia/nemotron-3.5-embed-1b:free` (multilingual), truncated to 1024 d | No model in memory: the API runs in ~140 MB, inside Render's free 512 MB / 0.1 CPU. Optional local mode with fastembed |
| Vector store | pgvector on Neon (HNSW, cosine) | Persistent and free; the Render free plan has no disk |
| LLM | OpenRouter, `openrouter/free` | OpenAI-compatible API, any model by config |
| Delivery | GitHub Actions → GHCR → GitOps repo → Render | Every release is a commit you can revert |

## Chat interface

Open the service URL (`/`): a ChatGPT-style interface, in French, served by the API itself. It can also be published as a static site (below), which is the better public link on Render's free plan.

- Conversations in the sidebar, kept in the browser (localStorage); follow-up questions send the last turns as context.
- Answers render `[n]` citations as buttons that open the matching excerpt; sources are listed under each answer.
- **Documents** panel: any visitor can drop PDF, Markdown or text files into a private trial space (see below). With the admin key saved, a switch sends uploads to the shared demo base instead.
- Light and dark themes, same blue-and-white design system as the portfolio; works on phones.

Plain HTML, CSS and an ES module in `app/static/`, no build step. Fonts are self-hosted (Figtree, Bricolage Grotesque, SIL OFL).

### Static site with a wake screen

On Render's free plan the API sleeps after 15 minutes without traffic and takes 30–60 s to start. Opened on the API's own URL, a visitor sees a blank page until then. Published as a Render **Static Site** (which never sleeps), the interface shows at once a wake screen that polls `/health`, then opens the chat when the API answers. An API that is already awake answers within 0.7 s and the screen never appears.

1. Render → **New → Static Site** → the `rag-docs` repository, branch `main`.
2. Build command: `bash deploy/build-static.sh`. Publish directory: `dist`.
3. Environment variable `API_URL` = `/api`.
4. Redirects/Rewrites → add a rule: Source `/api/*`, Destination `https://rag-docs-api-rlp6.onrender.com/*` (your API's URL), Action **Rewrite**.
5. Optional: Settings → Build Filters → included paths `app/static/**` and `deploy/**`, so only interface changes rebuild it.

With the rewrite, Render forwards `/api/*` to the API: for the browser everything is on one origin, so there is no CORS request for a browser or an extension to block (Firefox can fail cross-origin calls between two `onrender.com` services with "CORS request did not succeed", status null). `API_URL` can also be the API's `https://` URL, which then needs `CORS_ORIGINS` to allow the site.

The site is rebuilt by Render on each push; the API keeps its GitOps loop. The script writes `dist/static/config.js`, which tells the page where the API is; served by the API, that file is empty and the page calls its own origin.

## Visitor trial space

Visitors can test the service with their own files, no key needed:

- The browser generates a random session id (a UUID kept in localStorage) and sends it as `X-Session-Id` on every call.
- Documents uploaded without the admin key belong to that session. They are searched only for that session, listed only to it, and deleted after `VISITOR_TTL_MINUTES` (expired rows are swept every 5 minutes).
- Limits: `VISITOR_MAX_FILES` files of `VISITOR_MAX_UPLOAD_MB` each per session, `VISITOR_UPLOAD_RATE_LIMIT` upload requests per minute per IP, and at most `VISITOR_MAX_ACTIVE_DOCUMENTS` trial documents on the whole service.
- The **shared demo base** (uploads with `X-API-Key`) is visible to everyone and never expires. Only the admin key can delete from it.
- Set `VISITOR_UPLOADS=false` to turn trial uploads off.

The session id is not an account: anyone who has it can read that session's files. That is acceptable for a demo that warns visitors not to upload confidential documents.

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | – | Status, deployed version, document count |
| `GET` | `/config` | – | Upload limits the interface shows |
| `GET` | `/documents` | `X-Session-Id` optional | Shared documents, plus the caller's trial documents (`scope`, `expires_at`) |
| `POST` | `/documents` | `X-API-Key` (shared base) or `X-Session-Id` (trial space) | Upload and index `.pdf`, `.md`, `.txt` (multipart, field `files`) |
| `DELETE` | `/documents/{id}` | `X-API-Key`, or `X-Session-Id` for your own trial document | Remove a document and its chunks |
| `POST` | `/ask` | `X-Session-Id` optional (rate limited) | `{"question": "...", "top_k": 4, "history": [{"role": "user", "content": "..."}]}` → answer + sources |
| `GET` | `/` | – | Chat interface |

```bash
curl -X POST "$URL/documents" -H "X-API-Key: $KEY" -F "files=@guide.pdf" -F "files=@notes.md"
SID=$(python -c "import uuid; print(uuid.uuid4())")   # or try it as a visitor
curl -X POST "$URL/documents" -H "X-Session-Id: $SID" -F "files=@notes.md"
curl -X POST "$URL/ask" -H "Content-Type: application/json" -d '{"question": "How do I reset my password?"}'
```

```json
{
  "answer": "Open Settings, then Security, and choose Reset password [1].",
  "sources": [{"ref": 1, "filename": "guide.pdf", "chunk_index": 3, "score": 0.71, "excerpt": "…"}],
  "model": "openrouter/free"
}
```

Upload errors: `401` wrong admin key, `400` missing or invalid session id, `403` visitor uploads off, `409` trial space full, `413` file too large, `415` unsupported or empty file, `429` too many uploads, `502` embedding service failed, `503` too many trial documents on the service.

Design notes:
- **Privacy:** the free NVIDIA embedding endpoint logs requests. Don't index confidential documents with it; switch `EMBEDDING_MODEL` to a paid model or use `EMBEDDING_PROVIDER=local` for that.
- **Grounding:** the prompt allows only facts from the excerpts and asks for `[n]` citations. The model also gets the list of visible documents. When no chunk passes `MIN_SCORE` (typical for "which document is this?" or "summarize it"), it gets the best chunks plus each document's opening instead, and still answers "not in the documents" when they don't hold the answer. Sources returned are the excerpts the answer cites. With no document at all, the API answers without calling the LLM.
- **Free-model resilience:** an empty LLM answer is retried once; `<think>` blocks from reasoning models are removed.
- **Uploads are atomic per request:** every file is validated before anything is indexed.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # DATABASE_URL empty = in-memory store
uvicorn app.main:app --reload # chat: http://localhost:8000, API docs: /docs
```

Tests: `pytest` (unit tests run offline with fake embeddings and a fake LLM). With a Postgres that has pgvector, `TEST_DATABASE_URL=postgresql://… pytest` also runs the integration tests.

## Configuration

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | empty (in-memory) | Postgres with pgvector |
| `OPENROUTER_API_KEY` | empty (`/ask` off) | |
| `LLM_MODEL` | `openrouter/free` | Any OpenRouter model id |
| `ADMIN_API_KEY` | empty | `X-API-Key` for the shared demo base |
| `EMBEDDING_PROVIDER` | `openrouter` | `local` = fastembed in-process (`pip install -r requirements-local.txt`, ~400 MB RAM) |
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b:free` | Changing it requires re-indexing |
| `EMBEDDING_DIMENSIONS` | `1024` | Matryoshka truncation + re-normalisation; `0` keeps the full size (HNSW index only up to 2000) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `TOP_K` / `MIN_SCORE` | `4` / `0.25` | Retrieval |
| `MAX_UPLOAD_MB` | `10` | Per file, admin uploads |
| `VISITOR_UPLOADS` | `true` | Trial space on or off |
| `VISITOR_MAX_FILES` / `VISITOR_MAX_UPLOAD_MB` | `3` / `2` | Per session, per file |
| `VISITOR_TTL_MINUTES` | `60` | Lifetime of trial documents |
| `VISITOR_MAX_ACTIVE_DOCUMENTS` | `100` | Trial documents on the whole service |
| `VISITOR_UPLOAD_RATE_LIMIT` | `6` | Upload requests per minute per IP |
| `ASK_RATE_LIMIT` | `10` | Questions per minute per IP |
| `CORS_ORIGINS` | `*` | Comma-separated |

## CI/CD and GitOps

```mermaid
flowchart LR
  D[push to main] --> T[CI: ruff + pytest<br/>with pgvector service]
  T --> B[Build image<br/>ghcr.io/…/rag-docs:sha-xxxxxxx]
  B --> G[Commit new tag to<br/>rag-docs-gitops/render.yaml]
  G --> R[Reconcile workflow:<br/>Render deploy hook + imgURL]
  R --> H[Wait until /health<br/>reports that version]
```

- This repo never deploys. It builds an immutable image and **proposes the desired state** by committing the tag to [`rag-docs-gitops`](https://github.com/Patricklalaina/rag-docs-gitops).
- The GitOps repo is the single source of truth: its workflow makes Render run exactly the declared image, then checks `/health` until the live `version` matches.
- **Rollback:** `git revert` the deploy commit in `rag-docs-gitops`.

---

## Version française

API de questions-réponses sur vos propres documents. Vous envoyez des PDF, Markdown ou fichiers texte ; les réponses viennent **uniquement** de ces documents et citent les passages utilisés (`[1]`, `[2]`…).

**Fonctionnement :** les fichiers sont découpés en morceaux (LangChain), transformés en vecteurs par l'API d'embeddings d'OpenRouter (modèle multilingue gratuit, réduit à 1024 dimensions), puis stockés dans Neon avec pgvector. Aucun modèle ne tourne dans le conteneur : l'API tient dans environ 140 Mo, compatible avec le plan gratuit de Render. Une question est vectorisée, les passages les plus proches sont retrouvés (similarité cosinus), puis un LLM via OpenRouter rédige la réponse à partir de ces seuls passages. Si aucun passage n'est assez pertinent, le LLM reçoit la liste des documents et le début de chacun : il peut ainsi répondre à « quel document est-ce ? » ou « résume-le », et sinon répond que l'information n'est pas dans les documents. Sans aucun document, l'API répond directement, sans appeler le LLM.

**Interface :** ouvrez l'adresse du service. C'est une interface de chat façon ChatGPT, servie par l'API elle-même : discussions dans la barre latérale, citations cliquables, panneau Documents, thème clair et sombre.

**Site statique avec écran de réveil :** sur l'offre gratuite de Render, l'API s'endort après 15 minutes sans visite et met 30 à 60 s à redémarrer. Publiée comme *Static Site* Render (qui ne dort jamais), l'interface affiche tout de suite un écran « Réveil du serveur… » qui interroge `/health`, puis ouvre le chat dès que l'API répond. Si l'API est déjà réveillée, l'écran n'apparaît pas. Création : New → Static Site → dépôt `rag-docs` ; commande de build `bash deploy/build-static.sh` ; dossier publié `dist` ; variable `API_URL` = `/api` ; règle Redirects/Rewrites : source `/api/*`, destination `https://<adresse-de-l-api>/*`, action **Rewrite**. Render relaie alors les appels vers l'API : pour le navigateur tout est sur le même site, sans requête CORS à bloquer.

**Espace d'essai des visiteurs :** chaque visiteur peut importer ses propres fichiers sans clé. Le navigateur crée un identifiant de session aléatoire, envoyé dans l'en-tête `X-Session-Id`. Ces documents ne sont visibles et interrogeables que dans cette session, et sont supprimés après 60 minutes. Limites par défaut : 3 fichiers de 2 Mo par session, 6 envois par minute et par adresse IP, 100 documents d'essai au total. La **base de démo** commune, visible par tous, n'est modifiable qu'avec la clé d'administration (`ADMIN_API_KEY`), à saisir dans la section « Administration » du panneau. `VISITOR_UPLOADS=false` désactive l'espace d'essai.

**Lancer en local :** voir « Run locally » ci-dessus, puis ouvrez http://localhost:8000. `DATABASE_URL` vide = stockage en mémoire.

**Déploiement GitOps :** un push sur `main` lance les tests (dont une vraie base pgvector), construit l'image Docker, la publie sur GHCR, puis inscrit le nouveau tag dans le dépôt `rag-docs-gitops`. Ce dépôt décrit l'état voulu ; son workflow fait tourner exactement cette image sur Render et vérifie que `/health` affiche la bonne version. Revenir en arrière = annuler le commit dans le dépôt GitOps.

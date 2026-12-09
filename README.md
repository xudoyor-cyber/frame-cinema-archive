# FRAME — Cinema Archive

A semantic cinema discovery catalogue built with FastAPI, SQLite, and a custom editorial frontend.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m uvicorn server:app --reload
```

Open http://127.0.0.1:8000.

## Deploy to Vercel through GitHub

1. Create a GitHub repository named `frame-cinema-archive`.
2. Push the contents of this project folder to the repository root. Keep `server.py`, `cinema.db`, `requirements.txt`, `vercel.json`, `.python-version`, and `static/index.html` at the paths shown below.
3. In Vercel, choose **Add New → Project**, import the GitHub repository, and deploy. Vercel detects the FastAPI app from `server.py` and installs dependencies from `requirements.txt`.
4. Leave Build Command and Output Directory at their defaults/blank unless Vercel explicitly requests otherwise.
5. After deployment, open the assigned `*.vercel.app` URL. Check `/api/analytics` and `/docs` as basic diagnostics.

`vercel.json` explicitly includes `cinema.db` and `static/**` in the Python function bundle. `.python-version` pins Python 3.12.

## API

- `POST /api/search` — semantic search and filters.
- `GET /api/analytics` — catalogue statistics and chart data.
- `GET /api/presets` — search examples and mood presets.
- `GET /api/options` — dynamic filter options.
- `GET /docs` — OpenAPI documentation.

## Database behavior

The supplied `cinema.db` is opened in SQLite read-only mode. The application does not create, migrate, or modify the database. Vercel Functions have a read-only deployed filesystem (apart from temporary scratch space), which is compatible with this read-only database usage. Keep the database file in the repository root so it is bundled with the function.

## GitHub Pages note

GitHub Pages can publish the static HTML/CSS/JavaScript frontend, but it cannot run this Python/FastAPI backend or serve the SQLite database as an API. The complete FRAME application should therefore be hosted on Vercel. GitHub remains the source-code repository and automatically triggers new Vercel deployments when you push commits.

To use GitHub Pages for a separate static-only showcase, the frontend must be adapted to call the Vercel API using its absolute URL and the FastAPI app must allow that Pages origin through CORS. That is a separate deployment arrangement and is not needed for the recommended single-domain Vercel setup.

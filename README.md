# SigMatch AI — Standalone Signature Matching Web App

A standalone, zero-database web application for extracting and verifying handwritten signatures within a single multi-signature document or across multiple uploaded documents.

## Architecture & Pipeline

1. **Document Upload**: Upload 1 document containing multiple signatures, or 2–10 documents (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`).
2. **PDF Processing (`PyMuPDF` / `fitz`)**: Renders each PDF page at configurable DPI (default `200`) into BGR image matrices.
3. **Automatic Signature Detection (`RT-DETR` — Apache 2.0)**: Uses fine-tuned `PekingU/rtdetr_r18vd` (`models/rtdetr_signature/`) via Hugging Face `transformers` (no AGPL dependencies) to automatically locate signature bounding boxes on every page.
4. **Extraction & Preprocessing (`OpenCV`)**: Crops detected regions, normalizes uneven paper illumination, denoises, binarizes ink via Otsu thresholding, removes speckles via connected components, trims tightly around ink strokes, and centers onto a `224×224` canvas.
5. **Pairwise Verification (`PyTorch Siamese Neural Network`)**: Encodes each signature through a shared ResNet-18 twin encoder (`128-D` L2-normalized embedding) and computes calibrated match scores (`0–100%`), cosine similarity, Euclidean distance, and inferred signer clusters **without any registered signature database**.

## Local Development

```powershell
pip install -r requirements.backend.txt
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8010
```

Open `http://127.0.0.1:8010` in your browser.

## Deploying via Git (Vercel + Docker Backend)

Because `PyMuPDF`, `OpenCV`, `Ultralytics`, and `PyTorch` exceed Vercel's 250 MB Python Serverless bundle limit, this repository is configured to deploy from **one Git repo** as:
- **Frontend on Vercel** (`vercel.json` serves `app/static/`)
- **FastAPI ML Backend on Render / Railway / Google Cloud Run** (`Dockerfile` + `render.yaml`)

### 1. Push This Repo to GitHub
```powershell
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

### 2. Deploy the Backend Container from the Same Git Repo
- **Render**: New → *Blueprint* (uses `render.yaml`) or *Web Service* (Docker runtime) → select your GitHub repo.
- **Railway / Cloud Run**: Create a service from your GitHub repo using `Dockerfile` (recommended ≥2 GB RAM).
- Copy the deployed backend HTTPS URL (e.g. `https://sigmatch-ai-api.onrender.com`).

### 3. Deploy Frontend to Vercel via Git
1. In **Vercel Dashboard** → **Add New Project** → import the same GitHub repository.
2. Leave **Build Command** empty (Vercel automatically reads `vercel.json` with `outputDirectory: "app/static"`).
3. Click **Deploy**.
4. Connect the Vercel UI to your backend in either way:
   - **Direct (supports large PDF uploads > 4.5 MB)**: Open your Vercel URL, expand **Advanced Settings**, and paste your backend URL into **Backend API URL** (or share the link `https://your-app.vercel.app/?api=https://your-backend-url`).
   - **Same-origin rewrite**: Add `{ "source": "/api/(.*)", "destination": "https://YOUR-BACKEND-URL/api/$1" }` inside `"rewrites"` in `vercel.json` and push to Git.

## Training & Tests

```powershell
.venv\Scripts\python.exe scripts\train_siamese.py
.venv\Scripts\pytest.exe -v
```

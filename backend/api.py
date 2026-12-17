"""API opsional (FastAPI). uvicorn backend.api:app --host 0.0.0.0 --port ${PORT:-8000}
   Situs statis tidak bergantung pada API ini; disediakan untuk integrasi pihak lain."""
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from src import config as C

app = FastAPI(title="HydroWatch Indonesia API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])
def live(): return json.load(open(C.ROOT / "frontend/data/live.json"))


@app.get("/api/health")
def health(): x = live(); return dict(status="ok", updated=x["updated"], rivers=len(x["sites"]))
@app.get("/api/rivers")
def rivers(): return json.load(open(C.ROOT / "frontend/data/meta.json"))["sites"]
@app.get("/api/rivers/{site}")
def river(site: int):
    x = live()["sites"].get(str(site))
    if x is None: raise HTTPException(404, "Sungai tidak ada dalam jaringan pantauan")
    return x


app.mount("/", StaticFiles(directory=C.ROOT / "frontend", html=True))

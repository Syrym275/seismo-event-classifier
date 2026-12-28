"""
service.py - the ML service: an API and a small web page around pipeline.py.

  uvicorn service:app --port 8000          then open http://localhost:8000   (API description: /docs)
  docker compose up --build                the same in a container

GET  /health     is the service ready?
POST /predict    {"time": "2023-06-22T07:24:52", "lat": 49.956, "lon": 78.682, "depth": 0}  -> decision
GET  /explain/ID why did the networks decide like this? ID = event_id from the answer of /predict
GET  /latest     newest events in our regions (EMSC), without a prediction
GET  /history    the last answers of the service
"""
import csv
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import explain as X
import pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = threading.Lock()                                        # one event at a time: the download code is not thread-safe


@asynccontextmanager
async def lifespan(app):
    P.models()                                                 # load both networks once, at the start
    yield


app = FastAPI(title="Quake or Blast", version="1.0", lifespan=lifespan,
              description="Decides from seismic recordings whether an event in Central Asia was an earthquake or an explosion.")


class Event(BaseModel):
    time: datetime = Field(description="origin time, UTC", examples=["2023-06-22T07:24:52.74"])
    lat: float = Field(ge=-90, le=90, examples=[49.9558])
    lon: float = Field(ge=-180, le=180, examples=[78.6824])
    depth: float = Field(0, ge=0, le=700, description="km")


class Station(BaseModel):
    station: str
    km: float
    waveform: float
    spectrogram: float
    p: float


class Answer(BaseModel):
    event_id: str
    region: str
    answer: str = Field(description="earthquake, blast, probably an earthquake, probably a blast or unknown")
    action: str = Field(description="labeled automatically or sent to an analyst")
    reason: str
    p_blast: float | None
    stations: list[Station]
    limits: list[float]
    seconds: float


@app.get("/health")
def health():
    return {"status": "ok", "networks": sorted(P.models()), "limits": [P.LOW, P.HIGH]}


@app.post("/predict", response_model=Answer)
def predict(e: Event):
    t = e.time.astimezone(timezone.utc).replace(tzinfo=None) if e.time.tzinfo else e.time
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if t > now - timedelta(minutes=3):
        raise HTTPException(422, "The event is too new or in the future: the recording needs about 2 minutes.")
    if t.year < 1990:
        raise HTTPException(422, "No open recordings before 1990.")
    eid = re.sub(r"[^0-9A-Za-z_-]", "", f"ev_{t:%Y%m%dT%H%M%S}_{e.lat:.3f}_{e.lon:.3f}".replace(".", "p"))
    with LOCK:
        r = P.run_event(eid, t.isoformat(), e.lat, e.lon, e.depth, quiet=True)
    return r | {"limits": [P.LOW, P.HIGH]}


@app.get("/explain/{event_id}")
def explain(event_id: str):
    """Hide parts of the recordings one by one and see how the answer changes. Needs an earlier /predict of the event."""
    d = os.path.join(P.RUNS, event_id)
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,80}", event_id) or not os.path.exists(os.path.join(d, "dataset", "waveforms.hdf5")):
        raise HTTPException(404, "There is no recording for this event. Ask /predict first.")
    with LOCK:
        m = P.pd.read_csv(os.path.join(d, "dataset", "metadata.csv"), dtype={"event_id": str})
        x = P.C.read_waveforms(os.path.join(d, "dataset", "waveforms.hdf5"), m.trace_name)
        r = X.explain_event(P.models(), x, m.path_ep_distance_km.astype(float).tolist(),
                            [f"{a}.{b}" for a, b in zip(m.station_network_code, m.station_code)], P.THRESHOLD)
        with open(os.path.join(d, "explanation.json"), "w", encoding="utf-8") as f:
            json.dump(r, f)
    return r


@app.get("/latest")
def latest(days: float = 7, count: int = 8):
    try:
        return P.latest_events(min(max(days, 1), 30))[:min(max(count, 1), 50)]
    except Exception as ex:
        raise HTTPException(502, f"The event list (EMSC) does not answer: {type(ex).__name__}")


@app.get("/history")
def history(count: int = 20):
    f = os.path.join(P.RUNS, "predictions.csv")
    if not os.path.exists(f):
        return []
    with open(f, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))[-min(max(count, 1), 200):][::-1]


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(os.path.join(HERE, "web", "index.html"))

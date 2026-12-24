from starlette.applications import Starlette
from starlette.routing import Mount
from vivut.server import create_app

app = Starlette(routes=[Mount("/giong-doc", create_app())])
# ---8<---
from starlette.testclient import TestClient

with TestClient(app, base_url="http://localhost") as client:
    assert client.get("/giong-doc/health").status_code == 200
    answer = client.post("/giong-doc/v1/audio/speech", json={"model": "vivut-1.0", "voice": "adam", "input": "Xin chào!", "response_format": "wav"})
    assert answer.status_code == 200 and answer.content[:4] == b"RIFF"

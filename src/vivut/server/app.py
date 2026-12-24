"""The program that answers: all addresses, each with the interface that it belongs to."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.routing import Route, WebSocketRoute
from starlette.types import Scope

from vivut import ViVut

from . import conversation, gemini, google_cloud, google_common, openai_api, ours
from .errors import Refused
from .guard import Guard, place
from .service import Service, report, service_of
from .settings import Settings

Handler = Callable[[Request], Awaitable[Response]]


def _from_google(scope: Scope) -> bool:
    """Whether a library of Google asks. OpenAI and Google have a list of models at the same address."""
    return any(name in (b"x-goog-api-key", b"x-goog-api-client") for name, _ in scope["headers"])


def _interface(scope: Scope) -> Callable[[Refused], Response]:
    """Who words the errors of an address."""
    path = place(scope)
    if path.startswith(("/v1beta/interactions", "/v1/interactions")):
        return gemini.refuse_interaction
    if (
        path.startswith(("/v1beta", "/v1alpha", "/v1/text:", "/v1/voices"))
        or path.startswith("/v1/models/")
        and ":" in path
        or path.startswith("/v1/models")
        and _from_google(scope)
    ):
        return google_common.refuse
    if path.startswith(("/v1/audio", "/v1/models")):
        return openai_api.refuse
    return ours.refuse


def refusal(scope: Scope, e: Refused) -> Response:
    return _interface(scope)(e)


async def _models(request: Request) -> Response:
    return await (gemini.models if _from_google(request.scope) else openai_api.models)(request)


async def _model(request: Request) -> Response:
    return await (gemini.model if _from_google(request.scope) else openai_api.model)(request)


async def _voices(request: Request) -> Response:
    """Cloud Text-to-Speech and Gemini have a list at the same address, too."""
    genai = "genai" in request.headers.get("x-goog-api-client", "")
    return await (gemini.voices if genai else google_cloud.voices)(request)


def _answers(handler: Handler) -> Handler:
    async def answer(request: Request) -> Response:
        try:
            await service_of(request).start()
            return await handler(request)
        except ClientDisconnect:
            return Response(status_code=499)  # nobody is there to read it
        except RecursionError:
            return refusal(request.scope, Refused("invalid", "The request is nested too deeply."))
        except Exception as e:
            return refusal(request.scope, report(e))

    return answer


async def _other(request: Request, e: Exception) -> Response:
    """Addresses and methods that there are not."""
    status = e.status_code if isinstance(e, HTTPException) else 500
    kind = {404: "not found", 405: "wrong method"}.get(status, "failed")
    path, home = request.url.path[:200], request.scope.get("root_path", "") + "/"
    message = f"There is nothing at {request.method} {path}. The page at {home} shows what there is."
    return refusal(request.scope, Refused(kind, message))


ROUTES: list[tuple[str, str, Handler]] = [
    ("GET", "/", ours.page),
    ("GET", "/health", ours.health),
    ("GET", "/openapi.json", ours.description),
    ("POST", "/v1/normalize", ours.spoken),
    ("POST", "/v1/audio/speech", openai_api.speech),
    ("GET", "/v1/audio/voices", openai_api.voices),
    ("GET", "/v1/models", _models),
    ("GET", "/v1/models/{model}", _model),
    ("POST", "/v1/text:synthesize", google_cloud.synthesize),
    ("POST", "/v1beta1/text:synthesize", google_cloud.synthesize),
    ("GET", "/v1/voices", _voices),
    ("GET", "/v1beta1/voices", google_cloud.voices),
    ("GET", "/v1beta/voices", gemini.voices),
    ("GET", "/v1beta/models", gemini.models),
    ("GET", "/v1beta/models/{model}", gemini.model),
    ("POST", "/v1beta/models/{model}:{method}", gemini.generate),
    ("POST", "/v1/models/{model}:{method}", gemini.generate),
    ("POST", "/v1beta/interactions", gemini.interact),
    ("POST", "/v1/interactions", gemini.interact),
]


def create_app(settings: Settings | None = None, tts: ViVut | None = None) -> Starlette:
    """The server as an ASGI application, for uvicorn or hypercorn, or as a part of another one:

        app = Starlette(routes=[Mount("/speech", create_app())])  # or FastAPI: app.mount("/speech", create_app())

    Without ``settings`` the environment decides (VIVUT_API_KEY, VIVUT_PARALLEL, ...). It answers only as localhost
    and to the names in ``Settings(hosts=("api.example.com",))`` or VIVUT_HOSTS; "*" is every name. ``tts`` is a voice
    that is there already; otherwise one is loaded at the start.
    """
    settings = settings or Settings.read()
    service = Service(settings, tts)

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        await service.start()
        yield
        await service.stop()

    routes: list[Any] = [Route(path, _answers(handler), methods=[method]) for method, path, handler in ROUTES]
    for path in ("/v1beta/interactions/{rest:path}", "/v1/interactions/{rest:path}"):
        routes.append(Route(path, _answers(gemini.no_interaction), methods=["GET", "POST", "DELETE"]))
    routes.append(WebSocketRoute("/v1/stream", conversation.converse))
    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        middleware=[Middleware(Guard, settings=settings)],
        exception_handlers={404: _other, 405: _other},
    )
    app.state.service = service
    return app

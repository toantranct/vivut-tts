# ViVút as a server, from the root of the repository:
#
#     docker build -t vivut -f docker/Dockerfile .
#     docker run --rm -p 127.0.0.1:8040:8040 vivut
#
# AAC and M4A need PyAV: build with --build-arg EXTRAS=server,aac. It brings FFmpeg (LGPL) and libraries such as x264
# and x265 (GPL), so read their licences before you give such an image to others.

FROM python:3.13-slim AS build
WORKDIR /source
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src src
RUN python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM python:3.13-slim
ARG EXTRAS=server
COPY --from=build /wheels /wheels
RUN python -m pip install --no-cache-dir "$(ls /wheels/vivut-*.whl)[$EXTRAS]" && rm -r /wheels \
 && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin vivut
USER 10001

# Inside of a container 0.0.0.0 is only the container. Who can reach it is decided by -p or by "ports".
ENV VIVUT_HOST=0.0.0.0 VIVUT_PORT=8040 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8040
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=1s CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['VIVUT_PORT'] + '/health', timeout=4)"]
STOPSIGNAL SIGINT
CMD ["vivut", "serve"]

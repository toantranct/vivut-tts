---
title: Deploying the server
description: Open the ViVút server to a network with an API key and HTTPS, run it with systemd, mount it in a Starlette or FastAPI app, set limits and estimate capacity.
---
# Deploying the server

This page explains how to open the ViVút server to a network, run it as a service and set its limits. The server uses only the CPU, needs about {{n.python.memory}} MB of memory per process with the light edition, and writes no data to disk.

## Open to a network and set an API key {#open}

By default, the server only accepts requests from the computer it runs on. To let other machines call it, set an API key and use `--host 0.0.0.0`:

{{tabs}}
#### Linux, macOS

```sh
VIVUT_API_KEY=a-really-long-key vivut serve --host 0.0.0.0
```

#### PowerShell

```powershell
$env:VIVUT_API_KEY = "a-really-long-key"
vivut serve --host 0.0.0.0
```
{{/tabs}}

Clients send the key in the header `Authorization: Bearer <key>` or `x-goog-api-key: <key>`. The OpenAI and Google libraries add this header when `api_key` is set.

### Behind an HTTPS proxy {#proxy}

The server does not support HTTPS. On the Internet, put it behind Caddy, Nginx or another proxy with HTTPS, and declare the host name with `--allow-host`:

```sh
VIVUT_API_KEY=a-really-long-key vivut serve --allow-host voice.example.com
```

When the server runs at `127.0.0.1`, it returns status 403 for host names that have not been declared.

The proxy should buffer responses and limit the number of connections per IP address. Otherwise a few hundred clients that read slowly can use up all connections. With Nginx, `proxy_buffering` is on by default, and `limit_conn` limits the connections.

### Call the API from a web page {#cors}

Browsers can call the API from a page on another domain only if that domain is allowed:

```sh
vivut serve --cors https://your-page.example
```

Do not put the API key into the code of a web page, because everyone who opens the page can read it.

{{if docker}}
## Docker {#docker}

{{example:docker.sh}}

Or run `docker compose -f docker/compose.yaml up --build`. This configuration only accepts requests from the same computer, mounts the file system read-only and drops all privileges that are not needed.
{{end}}

## systemd {#systemd}

Install ViVút in a virtual environment of its own:

```sh
sudo python3 -m venv /opt/vivut
sudo /opt/vivut/bin/pip install "vivut[server]"
```

Save this file as `/etc/systemd/system/vivut.service`:

{{example:vivut.service}}

Behind a proxy, add `--allow-host voice.example.com` to the line `ExecStart`.

Enable the service:

```sh
sudo systemctl enable --now vivut
```

## Run ViVút Pro {#pro}

[ViVút Pro](/docs/pro/) reads both Vietnamese and English. Each server runs one edition:

```sh
vivut serve --edition pro
```

At the first start, the server downloads the model, {{n.pro.python_mb}} MB, and keeps it in the cache folder of the user who runs the server. To download it beforehand, run `vivut download pro` as the same user.

With the systemd service above, add three lines to the part `[Service]`. `CacheDirectory` creates the folder `/var/cache/vivut`, to which the service may write:

```ini
Environment=VIVUT_EDITION=pro
Environment=VIVUT_CACHE=/var/cache/vivut
CacheDirectory=vivut
```

If the server has no network, copy the model to it as described for [computers without a network](/docs/pro/#offline) and set `VIVUT_MODEL` to the path of that folder.

## Mount in a Starlette or FastAPI app {#mounted}

The server is an ASGI application and can be mounted at a path of an existing app:

{{example:mounted.py}}

With FastAPI, use `app.mount("/giong-doc", create_app())`. The endpoints then look like `/giong-doc/v1/audio/speech`.

By default, the mounted part only answers at `localhost`. If the app uses another host name, declare it:

```python
from vivut.server import Settings, create_app

create_app(Settings(hosts=("api.example.com",)))
```

The environment variable `VIVUT_HOSTS=api.example.com` does the same. The value `*` accepts all host names.

On Windows, add the option `--loop` when running the app with uvicorn (0.36 or later):

```sh
uvicorn main:app --loop asyncio:SelectorEventLoop
```

With the default event loop of Python on Windows, a few dozen connections that are reset before they are accepted make the server refuse all new connections. `SelectorEventLoop` does not have this fault, but the server stops when more than about 500 connections are open, so put a proxy that limits connections in front of it. `vivut serve` handles both cases by itself.

## Environment variables {#settings}

Most variables have a command-line option of the same name, see `vivut serve --help`. The API key and `VIVUT_CACHE` are only read from the environment.

| Variable | Default | Description |
|---|---|---|
| `VIVUT_HOST`, `VIVUT_PORT` | `127.0.0.1`, `8040` | Address and port of the server |
| `VIVUT_API_KEY` | none | API key. `/`, `/health`, `/openapi.json` and `/v1/audio/voices` need no key |
| `VIVUT_CORS` | none | Websites that may call the API from a browser |
| `VIVUT_HOSTS` | none | Host names that are accepted besides `localhost`, separated by commas. The command-line option is `--allow-host` |
| `VIVUT_WORKERS` | 1 | Number of processes. Each one loads its own model |
| `VIVUT_PARALLEL` | twice the number of CPU cores, at most 32 | Requests processed at the same time in one process |
| `VIVUT_QUEUE` | 100 | Requests that may wait in the queue. The next one gets status 429 |
| `VIVUT_PATIENCE` | 15 seconds | Longest wait in the queue, then status 429 |
| `VIVUT_MAX_CHARS` | 4,096 characters (OpenAI), 5,000 bytes (Google Cloud), 8,000 characters (Gemini) | Longest text in one request |
| `VIVUT_VOICE` | `mai-anh`, with ViVút Pro `bao-trang` | Voice used when a request does not choose one |
| `VIVUT_EDITION` | `light` | The edition, `light` or `pro` |
| `VIVUT_MODEL` | none | Folder of another model, or of the model of ViVút Pro on a computer without a network |
| `VIVUT_CACHE` | cache folder of the user | Where the model of ViVút Pro is kept |

## Estimate capacity {#capacity}

On a virtual machine of GitHub ({{n.speed.cpu}}), ViVút takes about {{n.python.work}} ms on one CPU thread to create one second of audio. On the slowest virtual machine in the [measurement](/docs/measurements/#github), it takes about {{n.python.slowest}} ms. ViVút Pro takes about twice as long as the light edition.

To find out the real capacity, run the measuring program from the [source code]({{repository}}) on the server where ViVút will be deployed:

```sh
python benchmarks/speed/server.py
```

It reports the latency to the first byte of audio, the requests per second and the memory with 1, 4 and 16 clients at the same time.

The busiest hour should use only about half of the measured capacity. The rest is for sudden peaks. When the server is overloaded, it returns status 429 with the header `Retry-After`.

Each process accepts a limited number of connections at the same time. Beyond that, the server returns status 503 or refuses the connection:

| Operating system | Connections |
|---|---|
| Windows | about 460 |
| Linux, macOS | about 990, or `ulimit -n` minus 50 if that is lower. macOS usually sets `ulimit -n` to 256 |

For more connections, use more processes with `--workers`, or put a proxy in front.

## Data and logs {#privacy}

The server sends neither text nor audio to the outside and stores neither of them. The log only contains the path, status code, number of bytes and processing time of each request.

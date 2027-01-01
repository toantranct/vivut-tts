---
title: System requirements
description: Browser versions, JavaScript runtimes, operating systems, Python versions, disk space and memory that ViVút needs. Measure the speed on your own device.
---
# System requirements

ViVút runs on the CPU and needs no GPU. This page lists the minimum requirements and the environments in which it has been tried.

Press the button to measure the speed of the light edition on this device:

{{device}}

## Browsers {#browser}

| Browser | Minimum version | Released |
|---|---|---|
| Chrome, Edge and other Chromium browsers | 93 | 2021 |
| Firefox | 114 | 2023 |
| Safari on macOS, iOS, iPadOS | 16.4 | 2023 |

The minimum versions follow from the features that the code uses. ViVút has been tried in Chrome, in Firefox 162 (Linux), in Safari (macOS), on an Android phone with Chrome and on an iPhone. You can send your result to [GitHub Issues]({{repository}}/issues).

On the first visit, the browser downloads {{web_mb}} MB, including the scripts, and keeps them in its cache. Laughter and breaths take about 0.14 MB more per voice. They are only downloaded when the text contains a tag such as `[cười]`. [ViVút Pro](/docs/pro/) downloads about {{pro_mb}} MB more when it is first used.

### Without WebAssembly {#without-webassembly}

ViVút computes with WebAssembly SIMD. WebAssembly may be turned off by the Lockdown Mode of iPhones, the enhanced security mode of Edge or on managed company computers. ViVút then switches to plain JavaScript automatically.

The audio is the same and the processing time is ten times longer or more. On one x64 computer, the speed in Chrome was about 6 times real time while other programs were running. A low-end phone may not reach real time. In that case, `play` waits until a few seconds of audio are ready, to avoid interruptions.

ViVút Pro does not run in plain JavaScript, see [Without WebAssembly SIMD](/docs/pro/#simd).

## Node.js, Deno, Bun, Cloudflare Workers {#runtimes}

| Runtime | Versions tried | Notes |
|---|---|---|
| Node.js | 20, 22, 24 | |
| Deno | 2.9 | Needs the permission `--allow-read` |
| Bun | 1.5 | |
| Cloudflare Workers | `workerd` on a local computer, not yet on Cloudflare's network | Takes about 2 MB of the upload. Needs a paid plan, because loading the model takes more than the 10 ms of CPU time in the free plan. ViVút Pro does not run there |

## Python {#python}

| Operating system | Processor | Python |
|---|---|---|
| Windows 10, 11 | Intel, AMD | 3.10–3.14 |
| Linux 64-bit: Ubuntu 20.04, Debian 10, Raspberry Pi OS 64-bit or later | Intel, AMD, ARM | 3.10–3.14 |
| macOS 14 or later | Apple silicon | 3.10–3.14 |
| macOS 13 or later | Intel | 3.10–3.13 |

The Python package does not run on Alpine Linux and on 32-bit operating systems. Windows on ARM needs a Python version for Intel, which has not been tried.

The list follows from the prebuilt versions of two dependencies, [ONNX Runtime](https://onnxruntime.ai) and sea-g2p, looked up on 24 December 2026. ViVút has been run on Windows 11 with Python 3.12, 3.13 and 3.14. ViVút Pro needs ONNX Runtime 1.20 or later.

| Size | Value |
|---|---|
| Download, including dependencies | from 62 MB (macOS) to 77 MB (Linux, Intel processor) |
| On disk | about 170 MB |
| Model of ViVút Pro, downloaded when it is first used | {{n.pro.python_mb}} MB |
| Memory while running | about {{n.python.memory}} MB |

## CPU and GPU {#cpu}

For live playback, a device has to create audio faster than real time. On a virtual machine of GitHub ({{n.speed.cpu}}), ViVút takes about {{n.python.work}} ms on one CPU thread to create one second of audio. On a Core i7-13700F, an efficiency core takes about twice as long as a performance core. A computer that is 20 times slower is still fast enough for live playback.

ViVút Pro takes about twice as long as the light edition: {{n.pro.work.pro:1}} ms compared with {{n.pro.work.light:1}} ms for one second of audio, on one CPU thread of an {{n.pro.work.cpu}} while other programs used nearly half of the processor.

A GPU does not make it faster, because the model is too small.

To measure the Python package on your computer, get the [source code]({{repository}}) and run:

```sh
python benchmarks/speed/python.py
```

A comparison with other systems is on the page [Measurements](/docs/measurements/#speed).

---
title: Use with AI assistants
short: AI assistants
description: Install the MCP server and the skill of ViVút for Claude Code, Claude Desktop, Codex, Cursor, VS Code and Gemini CLI to read Vietnamese aloud, create audio files and write code.
---
# Use with AI assistants

ViVút has an MCP server and a skill for AI assistants. With the MCP server, an assistant reads Vietnamese text aloud and creates WAV files on your computer, without an API key. The skill tells it how to write code with ViVút.

## Installation {#install}

| Assistant | How to install |
|---|---|
| [Claude Code](#claude-code) | `claude plugin install vivut --marketplace toantranct/vivut-tts` |
| [Codex](#codex) | `codex plugin marketplace add toantranct/vivut-tts`, then `codex plugin add vivut@vivut` |
| [Cursor (Grok Build)](#cursor) | <a href="cursor://anysphere.cursor-deeplink/mcp/install?name=vivut&amp;config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsInZpdnV0IiwibWNwIl19">Add the MCP server to Cursor</a> |
| [VS Code](#vscode) | [Install the plugin in VS Code](https://vscode.dev/redirect?url=vscode%3A%2F%2Fchat-plugin%2Finstall%3Fsource%3Dtoantranct%252Fvivut-tts%26plugin%3Dvivut) |
| [Claude Desktop](#claude-desktop) | Download [vivut.mcpb]({{repository}}/releases/latest/download/vivut.mcpb) and open it with Claude Desktop |
| [Gemini CLI](#gemini) | `gemini mcp add --scope user vivut npx -y vivut mcp` |
| [Other assistants with MCP support](#other) | Configure the command `npx -y vivut mcp` |

Node.js 20 or later is required. Claude Desktop brings its own Node.js.

After the installation, ask in plain words, for example "Read this summary aloud in Vietnamese" or "Create `thong-bao.wav` on my Desktop with a male southern voice".

### Start without npx {#installed}

At every start, `npx` checks the npm registry. On the test computer (Core i7-13700F, 24 December 2026) this took between 1.3 and 5 seconds, and it needs a network connection. To avoid it, install the command `vivut` once:

```sh
npm install -g vivut
```

Then write `vivut mcp` instead of `npx -y vivut mcp` in the configuration of the assistant. The MCP server is ready after about 0.2 seconds.

The plugins for Claude Code and Codex and the file `vivut.mcpb` contain the MCP server and do not use `npx`.

### Read English as well, with ViVút Pro {#pro}

By default, the MCP server uses the light edition, which reads Vietnamese only. To let the assistant read English as well, add `--edition pro` to the end of the command in the configuration of the assistant:

```sh
npx -y vivut mcp --edition pro
```

The environment variable `VIVUT_EDITION=pro` does the same. When it reads for the first time, the MCP server downloads [ViVút Pro](/docs/pro/), about {{pro_mb}} MB, from Hugging Face.

## Tools of the MCP server {#tools}

| Tool | Parameters | Description |
|---|---|---|
| `speak` | `text`, `voice`, `speed`, `wait` | Reads text aloud. Returns at once with the duration. The next text waits for its turn. With `wait: true`, it returns when the reading has ended |
| `stop` | none | Stops reading and drops the waiting texts |
| `save_speech` | `text`, `path`, `voice`, `speed`, `overwrite`, `words` | Writes a WAV file. With `words: true`, it returns the start and end of every word |
| `normalize_text` | `text` | Returns the text after normalization without creating audio |
| `list_voices` | none | Lists the voices and the tags that a text can contain |

`voice` and `speed` are the same as in [Python and JavaScript](/docs/reference/#options). `path` is a full path, or one that starts with `~`, and ends in `.wav`.

The MCP server communicates over stdio and supports the versions of the MCP protocol from 2024-11-05 to 2026-07-28.

## Skill {#skill}

The skill `vivut-vietnamese-tts` tells an assistant how to read text aloud, create audio files, write code with the Python or JavaScript package, and avoid common mistakes. The plugins for Claude Code, Codex and VS Code contain it. For other assistants, run this in the folder of your project:

```sh
npx skills add toantranct/vivut-tts
```

The tool `skills` needs Node.js 22.20 or later and supports Cursor, Gemini CLI and many other assistants. It sends anonymous usage statistics. Set the environment variable `DO_NOT_TRACK=1` to turn that off.

## Prompt for your project {#prompt}

Paste one of these prompts into the assistant that has your project open. It installs the package, writes an example and runs it.

{{tabs}}
#### Python

{{prompt:python}}

#### JavaScript

{{prompt:javascript}}

#### REST API

{{prompt:rest}}
{{/tabs}}

## Configuration for each assistant {#assistants}

### Claude Code {#claude-code}

The command in the [installation table](#install) installs a plugin with the MCP server and the skill. It needs Claude Code 2.1.292 or later. In a session, use `/plugin install vivut --marketplace toantranct/vivut-tts`.

To install only the MCP server:

```sh
claude mcp add --scope user vivut -- npx -y vivut mcp
```

`claude mcp list` shows whether the MCP server is connected.

### Codex {#codex}

The two commands in the [installation table](#install) install a plugin with the MCP server and the skill. Codex CLI, the IDE extension and the ChatGPT desktop app share this configuration.

To install only the MCP server:

```sh
npm install -g vivut
codex mcp add vivut -- vivut mcp
```

Codex waits about 1 second for an MCP server before the first turn. With `npx`, the ViVút tools may be missing in this turn.

`codex exec` cannot ask you for approval and therefore rejects `save_speech`. To allow it, add this to `~/.codex/config.toml`:

```toml
[mcp_servers.vivut.tools.save_speech]
approval_mode = "approve"
```

### Cursor {#cursor}

Cursor has been called Grok Build since 30 November 2026. The link and the configuration file are still the same. To install the MCP server by hand, add the following to `~/.cursor/mcp.json`. The command `grok` in the terminal reads this file, too.

```json
{
  "mcpServers": {
    "vivut": {
      "command": "npx",
      "args": ["-y", "vivut", "mcp"]
    }
  }
}
```

### VS Code {#vscode}

The link in the [installation table](#install) installs a plugin with the MCP server and the skill. To install only the MCP server, use [this link](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%257B%2522name%2522%253A%2522vivut%2522%252C%2522command%2522%253A%2522npx%2522%252C%2522args%2522%253A%255B%2522-y%2522%252C%2522vivut%2522%252C%2522mcp%2522%255D%257D), or run **MCP: Add Server** from the Command Palette, select **Command (stdio)** and enter `npx -y vivut mcp`.

### Claude Desktop {#claude-desktop}

If `vivut.mcpb` does not open by itself, go to **Settings > Desktop app > Extensions > Manage > Advanced settings**, select **Install Extension…** and choose the file.

### Gemini CLI {#gemini}

`gemini mcp list` shows whether the MCP server is connected. Install the skill with `npx skills add`, see [Skill](#skill).

### Other assistants {#other}

Most assistants with MCP support accept a configuration with `mcpServers` like that of [Cursor](#cursor).

## Updates {#update}

| Installed with | How to update |
|---|---|
| `npx -y vivut mcp` | Uses the latest version by itself |
| `npm install -g vivut` | `npm install -g vivut@latest` |
| Plugin for Claude Code | `claude plugin marketplace update vivut`, then `claude plugin update vivut@vivut`, then restart Claude Code |
| Plugin for Codex | `codex plugin marketplace upgrade vivut` |
| Plugin for VS Code | Run **Chat: Update Plugins** from the Command Palette |
| File `vivut.mcpb` for Claude Desktop | Download and install it again |
| `npx skills add` | `npx skills update vivut-vietnamese-tts` |

## No audio {#no-sound}

| Symptom | What to do |
|---|---|
| The assistant says that it has read the text, but there is no audio | The MCP server plays on the computer where it runs. Over SSH, in containers and in the cloud there is usually no loudspeaker. Ask the assistant for a WAV file |
| Linux: `There is no program on this computer that plays sound` | Install `pulseaudio-utils`, `alsa-utils`, `pipewire-bin` or `ffmpeg` |
| The assistant has no ViVút tools | `npx` starts slowly or has no network. See [Start without npx](#installed) |
| The audio ends too early with `claude -p` or `codex exec` | These commands stop the MCP server when they have answered. Ask the assistant to use `wait: true` |
| `vivut: the server for AI assistants is in the npm package` | The command `vivut` of the Python package comes first in the `PATH`. Use `npx -y vivut@latest mcp` |

On Linux, the MCP server uses the first audio player that works. To choose another program, set the environment variable `VIVUT_PLAYER`. The program receives 16-bit samples, one channel, 24,000 Hz, through stdin.

## What the MCP server can access {#access}

| Topic | Scope |
|---|---|
| Network | No connections, except to download ViVút Pro when it is first used. The conversation, including the text to be read, still goes to the provider of the assistant |
| Files | Only writes `.wav` files, at the path that the assistant asks for with `save_speech`. Replaces an existing file only with `overwrite: true`. On macOS, creates temporary files for playback and deletes them after playing |
| Programs | Only starts the audio player of the operating system: PowerShell on Windows, `afplay` on macOS, `paplay`, `aplay`, `pw-cat`, `ffplay` or `play` on Linux |
| Lifetime | Started by the assistant, and ends with the assistant |

---
title: Use with AI assistants
short: AI assistants
description: Connect ViVút with Claude Code, Claude Desktop, Codex, Cursor, VS Code or Gemini CLI: read Vietnamese aloud, make sound files, install ViVút in a project.
---
# Use with AI assistants

ViVút has an MCP server and a skill for AI assistants. With the MCP server, an assistant reads Vietnamese text aloud and makes WAV files during a conversation. The skill tells it how to write code with ViVút. Both run on your computer and need no API key.

## Installation {#install}

| Assistant | How to install |
|---|---|
| [Claude Code](#claude-code) | `claude plugin install vivut --marketplace toantranct/vivut-tts` |
| [Codex](#codex) | `codex plugin marketplace add toantranct/vivut-tts`, then `codex plugin add vivut@vivut` |
| [Cursor (now Grok Build)](#cursor) | <a href="cursor://anysphere.cursor-deeplink/mcp/install?name=vivut&amp;config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsInZpdnV0IiwibWNwIl19">Add the MCP server to Cursor</a> |
| [VS Code](#vscode) | [Install the plugin in VS Code](https://vscode.dev/redirect?url=vscode%3A%2F%2Fchat-plugin%2Finstall%3Fsource%3Dtoantranct%252Fvivut-tts%26plugin%3Dvivut) |
| [Claude Desktop](#claude-desktop) | Download [vivut.mcpb]({{repository}}/releases/latest/download/vivut.mcpb) and open it with Claude Desktop |
| [Gemini CLI](#gemini) | `gemini mcp add --scope user vivut npx -y vivut mcp` |
| [Other assistants with MCP support](#other) | Configure the command `npx -y vivut mcp` |

Node.js 20 or later is required. Claude Desktop brings its own Node.js.

After the installation, ask in plain words, for example "Read this summary aloud in Vietnamese" or "Make `thong-bao.wav` on my Desktop with a male southern voice".

### Start without npx {#installed}

`npx` asks the npm registry at every start. On our test computer (Core i7-13700F, 24 December 2026) this took between 1.3 and 5 seconds, and it needs a network connection. To avoid it, install the command `vivut` once:

```sh
npm install -g vivut
```

Then write `vivut mcp` instead of `npx -y vivut mcp` in the configuration of the assistant. The server is ready after about 0.1 seconds.

The plugins for Claude Code and Codex and the file `vivut.mcpb` contain the server and do not use `npx`.

## Tools of the MCP server {#tools}

| Tool | Parameters | Description |
|---|---|---|
| `speak` | `text`, `voice`, `speed`, `wait` | Reads text aloud. Returns at once with the duration, and the next text waits for its turn. With `wait: true` it returns when the reading has ended |
| `stop` | | Stops the reading and drops the texts that wait |
| `save_speech` | `text`, `path`, `voice`, `speed`, `overwrite`, `words` | Writes a WAV file. With `words: true` it returns the start and end of every word |
| `normalize_text` | `text` | Returns the text after normalization, without making sound |
| `list_voices` | | The voices and the tags that a text can contain |

`voice` and `speed` are the same as in [Python and JavaScript](/docs/reference/#options). `path` is a full path, or one that starts with `~`, and ends in `.wav`.

The server communicates over stdio and supports the versions of the MCP protocol from 2024-11-05 to 2026-07-28.

## Skill {#skill}

The skill `vivut-vietnamese-tts` tells an assistant how to read text aloud, make sound files, write code with the Python or JavaScript package and avoid the most common mistakes. The plugins for Claude Code, Codex and VS Code contain it. For other assistants, run this in the folder of your project:

```sh
npx skills add toantranct/vivut-tts
```

The command `skills` needs Node.js 22.20 or later and supports Cursor, Gemini CLI and many other assistants. It sends anonymous usage statistics. Set the environment variable `DO_NOT_TRACK=1` to turn that off.

## Prompt for your project {#prompt}

Paste the prompt into the assistant that has your project open. It installs the package, writes an example and runs it.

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

The command in the table installs a plugin with the MCP server and the skill. It needs Claude Code 2.1.292 or later. In a session, use `/plugin install vivut --marketplace toantranct/vivut-tts`.

To install only the MCP server:

```sh
claude mcp add --scope user vivut -- npx -y vivut mcp
```

`claude mcp list` shows whether the server is connected.

### Codex {#codex}

The two commands in the table install a plugin with the MCP server and the skill. Codex CLI, the IDE extension and the ChatGPT desktop app share this configuration.

To install only the MCP server:

```sh
npm install -g vivut
codex mcp add vivut -- vivut mcp
```

Codex waits about 1 second for an MCP server before the first turn. With `npx`, the first turn may have no ViVút tools.

`codex exec` cannot ask you for approval and therefore rejects `save_speech`. To allow it, add this to `~/.codex/config.toml`:

```toml
[mcp_servers.vivut.tools.save_speech]
approval_mode = "approve"
```

### Cursor (now Grok Build) {#cursor}

Cursor has been called Grok Build since December 2026. The link and the configuration file are still the same. To install the server by hand, add this to `~/.cursor/mcp.json`:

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

The link in the table installs a plugin with the MCP server and the skill. To install only the MCP server, use [this link](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%257B%2522name%2522%253A%2522vivut%2522%252C%2522command%2522%253A%2522npx%2522%252C%2522args%2522%253A%255B%2522-y%2522%252C%2522vivut%2522%252C%2522mcp%2522%255D%257D), or run **MCP: Add Server** from the Command Palette, select **Command (stdio)** and enter `npx -y vivut mcp`.

### Claude Desktop {#claude-desktop}

If `vivut.mcpb` does not open by itself, go to **Settings > Desktop app > Extensions > Manage > Advanced settings**, select **Install Extension…** and choose the file. The extension does not update itself. For a new version, download and install the file again.

### Gemini CLI {#gemini}

`gemini mcp list` shows whether the server is connected. The skill is installed with `npx skills add`, see [above](#skill).

### Other assistants {#other}

Most assistants with MCP support accept a configuration with `mcpServers` like that of [Cursor](#cursor).

## No sound {#no-sound}

| Symptom | What to do |
|---|---|
| The assistant says that it has read the text, but there is no sound | The server plays on the computer where it runs. Over SSH, in containers and in the cloud there is usually no loudspeaker. Ask the assistant for a WAV file |
| Linux: `There is no program on this computer that plays sound` | Install `pulseaudio-utils`, `alsa-utils`, `pipewire-bin` or `ffmpeg` |
| The assistant has no ViVút tools | `npx` starts slowly or has no network. See [Start without npx](#installed) |
| The sound ends too early with `claude -p` or `codex exec` | These commands end the server with their answer. Ask the assistant to use `wait: true` |
| The server does not start, and a voice says "mcp" | The command `vivut` of the Python package comes first. Use `npx -y vivut@latest mcp` |

On Linux the server uses the first player that works. To choose another program, set the environment variable `VIVUT_PLAYER`. The program receives 16-bit samples, one channel, 24,000 Hz, through stdin.

## What the server can access {#access}

- **Network:** no connections. Your text does not leave the computer. The conversation itself still goes to the provider of the assistant.
- **Files:** it only writes `.wav` files, at the path that the assistant asks for with `save_speech`, and it replaces an existing file only with `overwrite: true`. On macOS it makes temporary files for playback and deletes them after playing.
- **Programs:** it only starts the audio player of the operating system: PowerShell on Windows, `afplay` on macOS, `paplay`, `aplay`, `pw-cat`, `ffplay` or `play` on Linux.
- **Lifetime:** the assistant starts the server, and the server ends with the assistant.

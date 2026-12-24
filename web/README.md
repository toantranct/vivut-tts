# vivut.org

The website of ViVút: the demo, the documentation, the measurements. Static files, plain HTML, CSS and JavaScript, no framework and no bundler, so that it
stays fast and everybody can change it. One build script puts the frame around the pages, picks the language and copies the npm package from `../js`.

    cd web
    npm ci
    npm run build      # writes dist/site/
    npm run preview    # http://127.0.0.1:8050, with the headers that the real server sends

| Path | |
|---|---|
| `src/pages/home.html` | the first page, both languages in one file: `[[tiếng Việt||English]]` |
| `src/docs/*.md` | documentation, one file for each page and language; `src/docs.mjs` says what is possible in them, and has the groups and the order of the chapters. The build numbers chapters and `##` headings ("6.2"): never write a number into a heading, and never change an `{#anchor}` |
| `src/prompts/*.md` | what the button "Sao chép prompt cho AI" copies, one file for each way to install and language |
| `src/llms.md` | `/llms.txt`: what assistants should know. The build adds the list of pages; every page is also served as Markdown (`/docs/rest.md`), and all together as `/llms-full.txt` |
| `src/examples/` | the examples of the pages as files that can be run |
| `src/data/numbers.json` | all measured numbers, with date and conditions: change them only here. The size of the web model is read from its files |
| `src/data/benchmark.json` | what the systems of the comparison are, and how clear they are |
| `src/data/browsers.json` | how fast the voice is in real browsers, from the logs of the workflow "browsers", by the same tool. The first page leaves the place out as long as the list is empty |
| `src/data/github.json` | how fast they are, on the machines of GitHub. Never written by hand: start the workflow "speed", then `gh run view RUN --log > speed.log` and `node tools/github.mjs speed.log`. The big tables show `ubuntu-latest`, so all systems have to be in it |
| `src/js/`, `src/css/` | what the browser gets, as it is. Colours, type and spaces come from `src/css/tokens.css`: the site has a light theme (the default) and a dark one of its own, the logo and the pictures use `../brand/tokens.css` |
| `src/_headers`, `src/sw.js` | security policy and caching; the service worker that lets the page speak without a network |

If the package in this worktree is incomplete, set `VIVUT_JS` to the local JavaScript package directory for both the build and the checks.

**After the voice model has changed:** `npm run melodies`, then `npm run build`. It measures again what is drawn before anybody has pressed a button (the first sentence and
the six tones, `src/data/melodies.json`), and stops if a word of the first sentence is not spoken.

**Before Docker is shown:** the pages leave it out until somebody has built `docker/Dockerfile` and used the image. Then set `docker: true` in `site.config.mjs`.

**Checks:** `npm run check` looks at every link, anchor, title and both languages, lets the voice say all sentences of the first page, and runs every example of the pages
against the real packages. For the JavaScript examples of the language models it needs their libraries somewhere:
`npm install --prefix /tmp/clients openai @anthropic-ai/sdk @google/genai ai`, then `npm run check -- --modules /tmp/clients/node_modules`.

## Going online

The site is on Cloudflare Pages, project `vivut`. A new version, from a clean copy of `main`:

    npm ci && npm run build
    npx wrangler pages deploy dist/site --project-name vivut --branch main

With a project that is connected to Git instead, enter in the dashboard (Workers & Pages, Create, Pages, Connect to Git):

| Setting | Value |
|---|---|
| Root directory | `web` |
| Build command | `npm ci && npm run build` |
| Build output directory | `dist/site` |
| Environment variable | `NODE_VERSION` = `22` |

Then add the custom domain `vivut.org`, and a redirect from `www.vivut.org` to it. Visits are counted by Cloudflare Web Analytics, which puts its script into the pages by itself
(the owner's decision, 24 December 2026); the policy in `src/_headers` allows this one script, and the foot of every page says so. Leave Rocket Loader off. `<!--email_off-->` around every page (`src/layout.mjs`) stays: without it Cloudflare takes `vivut@1.0.0` for an e-mail address and puts "[email protected]" in its place. The addresses `contact@` and `security@vivut.org`
(`site.config.mjs`) have to be forwarded to somebody. `/.well-known/security.txt` names the second one and is valid for a year after each build. `_headers` carries the security policy and the caching: files under `/assets/<hash>/` and
`/vivut/<version>/` are kept for a year, because their address changes when they change; pages are always asked for again. Before the first time: the packages have to
be on PyPI and npm and the repository has to be public, or else the commands and links of the pages lead nowhere.

## For whoever continues the design

- **Installation comes first.** The headline describes the tool. The installation tabs, a copyable command and the shortest working example come before the editable sentence in the HTML.
  On wide screens they sit beside the demo on a twelve-column grid. At 56rem and below they stack. Keep the command in the first phone viewport and both parts in view at 1440 × 900.
- **Show the next step once.** The four facts lead into file and streaming examples, followed by the comparison, the six tones, the simulated reply and the limits and licence.
  The closing links return to the installation or open the manual. The home header stays in view when there is room. The manual has its own sticky navigation.
- **Keep the examples runnable.** The short examples live in `src/examples/quick.*`. Starting the server and sending a request from a second terminal have separate copy buttons.
  Tabs with the same title belong together on every page: whoever chooses JavaScript once sees it everywhere. The titles decide, not the order.
  All home panels are in the HTML and readable with scripting disabled. The copy buttons appear when the script runs and select the text if the browser denies clipboard access.
- **The voice is the picture.** The strokes follow the measured pitch and get thicker where the voice gets louder. At rest they are inked. During playback the ones still to come are pale.
  The canvas uses the width of its own column and the duration of the opening phrase. On phones it follows the voice. With reduced motion it turns pages instead of gliding.
- **One strong colour** (`--voice`, a soft coral) for the main button, for what is chosen or being read, and for ViVút among other systems. It is `--voice` as a ground with dark text on it, and `--voice-ink` as text, line or mark, because coral has to be darker on white. Everything else is neutral, links too. Separate sections with space and an occasional hairline, not with boxes.
  No gradients, shadows, card grids, stock illustrations or decoration on scroll. Moods are off in `site.config.mjs`.
- **Two themes.** Light, unless the visitor presses the button in the header. `src/js/theme.js` keeps the choice and sets `data-theme` before the style sheet is read; it is the only blocking script.
  Use the names of `tokens.css`, never a fixed colour, and look at every change in both themes.
- **Two weights.** Be Vietnam Pro for the page, JetBrains Mono for code and aligned figures in the tables. Vietnamese letters can carry two marks, so keep at least
  `--leading-tight` even in headings. Keep the name intact. A word or a stroke of the melody fades before it reaches an edge. The name goes last in page titles.
- **Keep comparisons reproducible.** Use the values, conditions and dates in `src/data/`. The browser model size comes from the actual package files.
  Name the machine and link the log of a measurement, keep the uncertainty beside the rates and distinguish transcription errors from the blind listening test.
  The sentences beside the scatter plot are conditional on the data. The tables in the manual show every row.
- **One table per measurement.** The home page starts with a selection that includes a faster, smaller model. A native `details` before each table controls the extra rows
  through CSS, including when JavaScript is disabled. Keep the table immediately after its disclosure. On phones the full speed view also reveals the secondary columns.
  The visitor's device (`#here`) stays in the sorted table in either view. After a press or the first playback, `src/js/speed.js` measures silently in the Worker,
  warms up once and takes the minimum of each metric over `browser_runs`. The scale expands if necessary.
- **Say why nothing can be heard.** `src/js/old.js` is written for every browser and speaks up when the other scripts could not start. `tooOld` in `src/js/voice.js` tells a browser that
  cannot run the voice from a network that is gone. Both lead to the page about browsers and devices.
- **Keep the first view below 100 KB compressed.** The build prints the size. The policy in `src/_headers` forbids inline styles and executable inline scripts.
  Use SVG attributes for positions and DOM APIs for live updates. Load everything from this origin.
- **Before shipping**, check both languages at 360, 390, 768, 1024, 1440 and 1920 pixels. Try the tabs with arrow keys, Home and End, copy each command,
  edit a long passage, listen, save the WAV, compare device speed in both views and reload offline after the voice has loaded.

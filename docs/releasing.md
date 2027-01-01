# Releasing a version (for maintainers)

Once, by a person with the accounts:

0. Mail: contact@vivut.org and security@vivut.org reach a person (Cloudflare, Compute -> Email Service -> Email Routing). Send a test to both from another account; the addresses are public in the README and in SECURITY.md.
1. GitHub: the repository, "Security" -> private vulnerability reporting on, branch `main` protected, environments `pypi` and `npm` with a required reviewer.
2. Two-factor authentication on for both accounts, PyPI and npm. Without it neither lets anybody publish. Keep the recovery codes somewhere safe.
3. PyPI: "Publishing" -> a pending publisher for GitHub: project `vivut`, owner `toantranct`, repository `vivut-tts`, workflow `release.yml`, environment `pypi`. It does not reserve the name; the first release does.
4. npm: a trusted publisher can only be added to a package that exists, so the first version is published by hand: `npm login`, then in `js` `npm publish --access public` (with `--tag next` for a version
   such as 1.0.0-rc.1), confirmed with the second factor. Then, in the settings of the package, the trusted publisher: `toantranct/vivut-tts`, `release.yml`, environment `npm`. If it is not used within two days it expires: delete it and add it again.
   The tag of that first version is pushed afterwards; the workflow sees that npm has it already and publishes the rest.
   No token is stored anywhere. npm shows where a package was built only if `repository` in `js/package.json` is the address of the repository.
5. Cloudflare Pages: connect the repository, settings in `web/README.md`, domain vivut.org.
6. Hugging Face: [qtoan23/ViVut-1.0](https://huggingface.co/qtoan23/ViVut-1.0), with `MODEL_CARD.md` as README, the files of `src/vivut/assets`, those of `js/src/*.bin` in `web/`, and one sample of each voice. For every new model: a new repository.
7. ViVút Pro: a repository of its own, `qtoan23/ViVut-Pro-1.0`, with `MODEL_CARD_PRO.md` as README, `LICENSE`, `NOTICE`, the files that `python scripts/pack_pro.py EXPORT_DIR OUT_DIR --sounds FILE --address URL` writes, and one sample of each voice in `samples/`.
   The package only takes files with the SHA-256 in `src/vivut/pro.json`, which the script writes, too. So a file that a released version fetches must never change: publish it first, and let `--address` name the commit (`.../resolve/<commit>/`), not `main`.
   `node js/tools/sizes.mjs` then takes the same address into the JavaScript package, whose files are in the folder `js` of that repository.
   Before that, load the packed files with ONNX Runtime 1.20.0 and 1.23.2 as well: the newest version can write what older ones refuse.

For every version:

1. The same number in `src/vivut/_version.py` and `js/package.json`, `CHANGELOG.md` up to date. Before a final version: `1.0.0rc1` for Python is `1.0.0-rc.1` for npm and `v1.0.0-rc.1` as a tag.
2. All checks green. Listen to the example sentences yourself, in every voice, in Python and in the browser.
3. `git tag v1.0.0 && git push origin v1.0.0`. The workflow builds, a person approves, both packages and the GitHub release appear.
4. Install both packages from the registries in an empty folder and run the quick starts of the README.

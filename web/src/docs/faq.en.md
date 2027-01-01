---
title: Frequently asked questions
short: FAQ
description: Limits of ViVút and answers about languages, cost, network, privacy, phones, length of texts and misreadings. Contact addresses.
---
# Frequently asked questions

This page lists the limits of ViVút, frequently asked questions and contact addresses.

## Limits {#limits}

- The light edition reads Vietnamese only, [ViVút Pro](/docs/pro/) reads Vietnamese and English. Each edition has four built-in voices.
- With the light edition, foreign words and names inside a Vietnamese sentence are read approximately.
- Does not sing and does not clone voices.
- Moods are an [experimental](/docs/voices/#moods) feature.
- A syllable on its own is harder to understand than inside a sentence.
- The light edition always reads the same text with the same parameters in the same way. With ViVút Pro, [every reading is different](/docs/pro/#seed).
- The voices of the light edition are less lively than those of large models.

## Does it read English? {#languages}

Yes, with [ViVút Pro](/docs/pro/), the edition that reads Vietnamese and English in one text. The light edition reads Vietnamese only, and English words in a sentence approximately. ViVút does not read other languages.

## Light edition or ViVút Pro? {#editions}

For text in Vietnamese only, use the light edition: it is clearer, needs about half the processing time and no further download. For text with English in it, use ViVút Pro. See [Which edition to choose](/docs/pro/#choose).

## Does it cost anything? {#price}

No. ViVút is licensed under Apache 2.0, which allows commercial use. See [Licence](/docs/licence/).

## Does it need a network connection? {#network}

The Python package, the JavaScript package in Node.js and the server contain the model and make no network calls at run time. In a browser, the model is downloaded once. The model of ViVút Pro is downloaded from Hugging Face when it is first used, and then kept. After the first visit, the site vivut.org can still create speech without a network.

## Is the text sent anywhere? {#privacy}

No. The audio is created on the machine that runs ViVút: your computer, the browser of your users or your server. The site vivut.org counts visits with Cloudflare Web Analytics and uses no cookies.

## Does it run on phones? {#phones}

Phone browsers since about 2023 have the features that ViVút needs. On a vivo X200 Pro mini with Chrome, ViVút is 219 times faster than real time (the button that measures the speed, fastest of six runs, 24 December 2026). It has also been tried on an iPhone and speaks normally there. The page [System requirements](/docs/devices/) has a button that measures the speed on the device in use. You can send your result and any errors to [GitHub Issues]({{repository}}/issues).

## Why is the first playback slower? {#first-time}

The browser has to download ViVút ({{web_mb}} MB including the scripts, about {{pro_mb}} MB more for ViVút Pro) the first time. After that, audio starts within some tens of milliseconds. In your own program, call `ViVut.load()` when the page opens, so that the model is ready before it is needed.

## How long can a text be? {#length}

`stream` has no limit. `speak` keeps the whole audio in memory, about 96 KB per second, so use `stream` for long texts.

By default, the server accepts at most 4,096 characters per request, like OpenAI's API. Change the limit with the [environment variable](/docs/server/#settings) `VIVUT_MAX_CHARS`.

## What can I do when a text is misread? {#misreading}

Use `normalize` to see the text after normalization and write the misread part out in words, as described in [Preview and correct a reading](/docs/text/#preview). Report the sentence with the [issue form]({{repository}}/issues/new?template=misreading.yml).

## Will there be more voices? {#more-voices}

Each edition has four voices at the moment. New voices, if any, will be announced in the [repository]({{repository}}).

## Contact {#contact}

| Topic | Address |
|---|---|
| Misreadings, bugs, feature requests | [GitHub Issues]({{repository}}/issues) |
| Everything else | [{{email}}](mailto:{{email}}) |
| Security vulnerabilities | [{{security}}](mailto:{{security}}). Do not publish them before they are fixed |

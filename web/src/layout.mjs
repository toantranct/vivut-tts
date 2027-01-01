/** The frame around every page. */
const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

const WORDS = {
  vi: { skip: 'Tới nội dung', docs: 'Tài liệu', short: 'Tài liệu', measured: 'Kết quả đo', source: 'Mã nguồn trên GitHub', main: 'Điều hướng chính', foot: 'Cuối trang', other: 'English', otherLang: 'en',
    sections: 'Các phần trên trang', close: 'Đóng menu', demo: 'Nghe thử', tones: 'Sáu thanh', uses: 'Ứng dụng', stream: 'Đọc từ LLM', limitsHome: 'Trước khi sử dụng',
    install: 'Cài đặt', assistants: 'Trợ lý AI', compare: 'So sánh', licence: 'Giấy phép và ghi công', limits: 'Câu hỏi thường gặp',
    nothing: 'Trang này đếm lượt truy cập bằng Cloudflare Web Analytics, không dùng cookie. Văn bản bạn nhập không rời khỏi trình duyệt.', about: 'Mã nguồn mở theo giấy phép Apache 2.0.',
    light: 'Chuyển sang nền sáng', dark: 'Chuyển sang nền tối', contact: 'Liên hệ', weakness: 'Báo lỗ hổng bảo mật' },
  en: { skip: 'Skip to content', docs: 'Documentation', short: 'Docs', measured: 'Measurements', source: 'Source code on GitHub', main: 'Main', foot: 'Footer', other: 'Tiếng Việt', otherLang: 'vi',
    sections: 'On this page', close: 'Close menu', demo: 'Listen', tones: 'Six tones', uses: 'Uses', stream: 'LLM streaming', limitsHome: 'Before you use ViVút',
    install: 'Install', assistants: 'AI assistants', compare: 'Benchmarks', licence: 'Licence and credits', limits: 'FAQ',
    nothing: 'This site counts visits with Cloudflare Web Analytics, without cookies. The text you enter does not leave your browser.', about: 'Open source under the Apache 2.0 licence.',
    light: 'Switch to the light theme', dark: 'Switch to the dark theme', contact: 'Contact', weakness: 'Report a vulnerability' },
};

export function layout({ site, path, lang, title, description, body, kind, scripts, file }) {
  const t = WORDS[lang], home = lang === 'vi' ? '/' : '/en/', url = (l) => `${site.url}${l === 'vi' ? path : `/en${path}`}`;
  const missing = kind === 'missing', here = (at) => (path === at ? ' aria-current="page"' : '');
  const other = t.otherLang === 'vi' ? path : `/en${missing ? '/' : path}`;
  const picture = `${site.url}/share-${lang}.png`;
  const logo = (height) => site.logo.replace('<svg ', `<svg width="${Math.round((height * 275) / 93)}" height="${height}" `);
  const structured = kind === 'home' && {
    '@context': 'https://schema.org',
    '@type': 'SoftwareApplication',
    name: site.name,
    url: url(lang),
    description,
    applicationCategory: 'DeveloperApplication',
    operatingSystem: 'Web, Windows, macOS, Linux',
    softwareVersion: site.version,
    license: 'https://www.apache.org/licenses/LICENSE-2.0',
    inLanguage: ['vi', 'en'],
    isAccessibleForFree: true,
    offers: { '@type': 'Offer', price: 0, priceCurrency: 'VND' },
    sameAs: [site.repository, site.model],
  };
  const intact = body.replaceAll('ViVút Pro', 'ViVút\u00a0Pro'); // no line ends in the middle of the name
  const modules = scripts.length ? [...new Set([...scripts, 'js/voice.js', ...(kind === 'home' ? ['js/score.js', 'js/pitch.js', 'js/speed.js'] : [])])] : [];
  return `<!doctype html>
<html lang="${lang}" data-package="${site.package}"${site.pro ? ` data-pro="${site.pro}"` : ''}>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escape(title)}</title>
${missing ? '<meta name="robots" content="noindex">' : `<meta name="description" content="${escape(description)}">
<link rel="canonical" href="${url(lang)}">
<link rel="alternate" hreflang="vi" href="${url('vi')}">
<link rel="alternate" hreflang="en" href="${url('en')}">
<link rel="alternate" hreflang="x-default" href="${url('vi')}">${file ? `\n<link rel="alternate" type="text/markdown" href="${file}">` : ''}
<meta property="og:type" content="${kind === 'home' ? 'website' : 'article'}">
<meta property="og:site_name" content="${site.name}">
<meta property="og:title" content="${escape(title)}">
<meta property="og:description" content="${escape(description)}">
<meta property="og:url" content="${url(lang)}">
<meta property="og:locale" content="${lang === 'vi' ? 'vi_VN' : 'en_US'}">
<meta property="og:image" content="${picture}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">`}
<meta name="theme-color" content="#ffffff">
<meta name="color-scheme" content="light">
<script src="${site.assets}/js/theme.js"></script>
<link rel="preload" href="${site.assets}/fonts/be-vietnam-pro-400.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="${site.assets}/fonts/be-vietnam-pro-600.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${site.assets}/css/site.css">${kind === 'docs' ? `\n<link rel="stylesheet" href="${site.assets}/css/docs.css">` : ''}
<link rel="icon" href="/favicon.ico" sizes="32x32">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
${modules.map((name) => `<link rel="modulepreload" href="${site.assets}/${name}">`).join('\n')}
${structured ? `<script type="application/ld+json">${JSON.stringify(structured).replaceAll('<', '\\u003c')}</script>` : ''}
</head>
<body class="${kind}">
<!--email_off-->
<a class="skip" href="#content">${t.skip}</a>
<header class="top">
<div class="wrap">
  <a class="brand" href="${home}"${here('/')}>${logo(30)}</a>
  <nav aria-label="${t.main}">
    ${kind === 'home' ? `<div id="sections" popover>
      <button type="button" class="close-sections" popovertarget="sections" popovertargetaction="hide" aria-label="${t.close}"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="m5 5 14 14M5 19 19 5"/></svg></button>
      <a href="#demo">${t.demo}</a>
      <a href="#install">${t.install}</a>
      <a class="narrow" href="#pitch">${t.tones}</a>
      <a class="narrow" href="#uses">${t.uses}</a>
      <a class="narrow" href="#streaming">${t.stream}</a>
      <a href="#assistants">${t.assistants}</a>
      <a href="#measured">${t.compare}</a>
      <a class="narrow" href="#plain-title">${t.limitsHome}</a>
      <a class="narrow" href="${site.repository}" aria-label="${t.source}">GitHub</a>
      <a class="narrow" href="${site.model}">Hugging Face</a>
    </div>` : ''}
    <a href="${home}docs/"${kind === 'docs' && path !== '/docs/measurements/' ? ' aria-current="true"' : ''}>${t.short}</a>
    ${kind === 'home' ? '' : `<a class="wide" href="${home}docs/measurements/"${here('/docs/measurements/')}>${t.measured}</a>`}
    <a class="source" href="${site.repository}" aria-label="${t.source}">GitHub<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 12 12 4M4 4h8v8" fill="none" stroke="currentColor" stroke-width="1.5"/></svg></a>
    <a class="source wide" href="${site.model}">Hugging Face<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 12 12 4M4 4h8v8" fill="none" stroke="currentColor" stroke-width="1.5"/></svg></a>
    <a class="language" href="${other}" lang="${t.otherLang}" hreflang="${t.otherLang}">${t.other}</a>
    <button type="button" class="theme" aria-label="${t.dark}" data-light="${t.light}" data-dark="${t.dark}"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path class="sun" d="M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/><path class="moon" d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2z"/></svg></button>
    ${kind === 'home' ? `<button type="button" class="sections-toggle" popovertarget="sections" aria-label="${t.sections}"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M3 6h18M3 12h18M3 18h18"/></svg></button>` : ''}
  </nav>
</div>
</header>
<main id="content" tabindex="-1">
${intact}
</main>
<footer class="bottom wrap">
  <div><a class="brand" href="${home}">${logo(24)}</a>
    <p>${t.about}</p>
    <p>${t.nothing}</p>
    <p>${t.contact}: <a href="mailto:${site.email}">${site.email}</a><br>${t.weakness}: <a href="mailto:${site.security}">${site.security}</a></p>
  </div>
  <nav aria-label="${t.foot}">
    <a href="${home}docs/">${t.docs}</a>
    <a href="${home}docs/measurements/">${t.measured}</a>
    <a href="${home}docs/faq/">${t.limits}</a>
    <a href="${home}docs/licence/">${t.licence}</a>
    <a href="${site.repository}">GitHub</a>
    <a href="${site.model}">Hugging Face</a>
    <a href="${other}" lang="${t.otherLang}" hreflang="${t.otherLang}">${t.other}</a>
  </nav>
</footer>
${scripts.map((name) => `<script type="module" src="${site.assets}/${name}"></script>`).join('\n')}
${kind === 'home' ? `<script defer src="${site.assets}/js/old.js"></script>\n` : ''}<script type="module" src="${site.assets}/js/offline.js"></script>
<!--/email_off-->
</body>
</html>
`;
}

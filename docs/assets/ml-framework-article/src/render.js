// Render standalone HTML pages in this directory to PNG (1000 px wide, height from the body, @2x).
// Usage: node render.js fig-0-harness [...]. Each PNG is written beside its HTML source; copy it up one directory.
// Needs Playwright with Chromium, and the Inter and JetBrains Mono fonts installed.
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const names = process.argv.slice(2);
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1000, height: 600 }, deviceScaleFactor: 2 });
  for (const name of names) {
    const page = await context.newPage();
    await page.goto('file://' + path.join(__dirname, name + '.html'));
    await page.evaluate(() => document.fonts.ready);
    const report = await page.evaluate(() => {
      const out = { overflow: [], minFont: 999, words: 0, h: document.body.offsetHeight };
      const h1 = document.querySelector('h1');
      out.words = document.body.innerText.replace(h1 ? h1.innerText : '', '').split(/\s+/).filter(w => /[A-Za-z0-9]/.test(w)).length;
      for (const el of document.querySelectorAll('body *')) {
        if (el.closest('svg')) continue;
        const cs = getComputedStyle(el);
        const hasText = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
        if (hasText) out.minFont = Math.min(out.minFont, parseFloat(cs.fontSize));
        if ((el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1) && el.clientWidth > 0)
          out.overflow.push((el.className || el.tagName) + ': ' + el.textContent.trim().slice(0, 30));
        const r = el.getBoundingClientRect();
        if (hasText && (r.right > 1000 - 20 || r.left < 20)) out.overflow.push('EDGE ' + (el.className || el.tagName) + ': ' + el.textContent.trim().slice(0, 30) + ' ' + Math.round(r.left) + '-' + Math.round(r.right));
      }
      return out;
    });
    await page.setViewportSize({ width: 1000, height: report.h });
    await page.screenshot({ path: path.join(__dirname, name + '.png') });
    console.log(name, JSON.stringify(report));
    await page.close();
  }
  await browser.close();
})();

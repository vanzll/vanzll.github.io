(() => {
  const buttons = document.querySelectorAll('[data-language-option]');
  const panels = [...document.querySelectorAll('[data-language-panel]')];
  if (buttons.length !== 2 || panels.length !== 2) return;

  function selectLanguage(language) {
    const visible = panels.find(panel => !panel.hidden);
    if (visible?.dataset.languagePanel === language) return;
    const section = [...visible.querySelectorAll('h2[data-section-key]')]
      .filter(heading => heading.getBoundingClientRect().top <= 110).pop();
    const previousOffset = section?.getBoundingClientRect().top;
    panels.forEach(panel => { panel.hidden = panel.dataset.languagePanel !== language; });
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
    document.querySelectorAll('[data-i18n]').forEach(element => {
      element.textContent = element.dataset[language];
    });
    document.querySelectorAll('.article-toc a[data-section-key]').forEach(link => {
      link.setAttribute('href', `#${language}-${link.dataset.sectionKey}`);
    });
    buttons.forEach(button => {
      const active = button.dataset.languageOption === language;
      button.setAttribute('aria-pressed', String(active));
      // The local comment editor uses this selector to switch to the other language.
      button.toggleAttribute('data-language-toggle', !active);
    });
    document.title = `${document.querySelector('.article-header h1').textContent} | Zhenglin Wan`;
    if (section) {
      const destination = document.getElementById(`${language}-${section.dataset.sectionKey}`);
      window.scrollBy({ top: destination.getBoundingClientRect().top - previousOffset, behavior: 'instant' });
    }
    document.dispatchEvent(new CustomEvent('blog:languagechange', { detail: { language } }));
  }
  buttons.forEach(button => {
    button.addEventListener('click', () => selectLanguage(button.dataset.languageOption));
  });

  // A shared section link can point into the non-default language.
  function revealTranslation() {
    const target = document.getElementById(location.hash.slice(1));
    const panel = target?.closest('[data-language-panel]');
    if (!panel?.hidden) return;
    selectLanguage(panel.dataset.languagePanel);
    target.scrollIntoView({ behavior: 'instant', block: 'start' });
  }
  window.addEventListener('hashchange', revealTranslation);
  revealTranslation();
})();

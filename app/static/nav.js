/* 统一顶栏 + 主题切换（三个页面共用，保证导航位置和配色完全一致） */
(function () {
  // 1) 先把主题定下来，避免闪白
  var saved = localStorage.getItem('p2-theme');
  var systemDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = saved || (systemDark ? 'dark' : 'light');

  var LABEL = { light: '☾ 夜间', dark: '☀ 白天' };

  function applyButton(btn) {
    btn.textContent = LABEL[document.documentElement.dataset.theme] || '主题';
  }

  function toggle() {
    var next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('p2-theme', next);
    var btn = document.getElementById('theme-btn');
    if (btn) applyButton(btn);
  }

  document.addEventListener('DOMContentLoaded', function () {
    var host = document.getElementById('topbar');
    if (!host) return;
    var page = document.body.dataset.page || '';
    host.className = 'topbar';
    host.innerHTML =
      '<span class="brand">= 筑安慧眼</span>' +
      '<nav>' +
      '<a href="/" data-p="events">事件中心</a>' +
      '<a href="/live.html" data-p="live">实时监控</a>' +
      '<a href="/stats.html" data-p="stats">统计</a>' +
      '</nav>' +
      '<span class="spacer"></span>' +
      '<span class="status" id="top-status"></span>' +
      '<button class="theme-btn" id="theme-btn" type="button"></button>';
    host.querySelectorAll('a[data-p]').forEach(function (a) {
      if (a.dataset.p === page) a.classList.add('on');
    });
    var btn = document.getElementById('theme-btn');
    applyButton(btn);
    btn.addEventListener('click', toggle);
  });
})();

// S²V2V project page: load and play the result videos only while they are on screen,
// copy the BibTeX, and mark the current section in the section bar.
(function () {
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var videos = Array.prototype.slice.call(document.querySelectorAll('video[data-src]'));

  function load(v) {
    if (!v.getAttribute('src')) v.setAttribute('src', v.getAttribute('data-src'));
  }
  function play(v) {
    load(v);
    var p = v.play();
    if (p && p.catch) p.catch(function () { v.controls = true; });
  }

  if (reduceMotion) {
    // no autoplay: show the controls and let the visitor start each video
    videos.forEach(function (v) { v.controls = true; v.preload = 'none'; load(v); });
  } else if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) play(e.target);
        else if (!e.target.paused) e.target.pause();
      });
    }, { rootMargin: '250px 0px', threshold: 0 });
    videos.forEach(function (v) { io.observe(v); });
  } else {
    videos.forEach(play);
  }

  // copy BibTeX
  var btn = document.getElementById('copy');
  var bib = document.getElementById('bib');
  if (btn && bib) {
    btn.addEventListener('click', function () {
      var done = function (msg) {
        btn.textContent = msg;
        setTimeout(function () { btn.textContent = 'Copy'; }, 1600);
      };
      var select = function () {
        var r = document.createRange();
        r.selectNodeContents(bib);
        var s = window.getSelection();
        s.removeAllRanges();
        s.addRange(r);
        done('Selected');
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(bib.textContent).then(function () { done('Copied'); }, select);
      } else {
        select();
      }
    });
  }

  // current section in the section bar
  var links = Array.prototype.slice.call(document.querySelectorAll('.toc a'));
  if (links.length && 'IntersectionObserver' in window) {
    var byId = {};
    links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a; });
    var bar = document.querySelector('.toc .scroll');
    var so = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        var a = byId[e.target.id];
        if (!a) return;
        links.forEach(function (l) { l.classList.toggle('on', l === a); });
        if (bar && bar.scrollWidth > bar.clientWidth) {
          bar.scrollTo({ left: a.offsetLeft - (bar.clientWidth - a.offsetWidth) / 2, behavior: 'smooth' });
        }
      });
    }, { rootMargin: '-45% 0px -54% 0px' });
    document.querySelectorAll('main > section[id]').forEach(function (s) { so.observe(s); });
  }
})();

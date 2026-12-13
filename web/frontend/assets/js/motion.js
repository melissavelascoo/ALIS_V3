"use strict";

/* Efectos de interfaz.
 * No accede a la cámara, fotogramas, canvas, imágenes ni red.
 * Toda la lógica funcional continúa intacta en app.js.
 */
(function enhanceALISAppearance() {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const reveals = Array.from(document.querySelectorAll("[data-reveal]"));
  if (!reduceMotion.matches && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries, io) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          io.unobserve(entry.target);
        }
      }
    }, { threshold: 0.05, rootMargin: "0px 0px 100px 0px" });
    reveals.forEach((node) => observer.observe(node));
    document.body.classList.add("motion-ready");
  } else {
    reveals.forEach((node) => node.classList.add("is-visible"));
  }

  // Reinicia una animación CSS de un solo uso.
  const replay = (node, name) => {
    if (!node || reduceMotion.matches) return;
    node.classList.remove(name);
    void node.offsetWidth;
    node.classList.add(name);
    node.addEventListener("animationend", (event) => {
      if (event.target === node) node.classList.remove(name);
    }, { once: true });
  };

  const switcher = document.querySelector("#switchDirectionBtn");
  switcher?.addEventListener("click", () => {
    replay(switcher, "switch-pop");
    replay(document.querySelector("#originLanguage"), "swap-from-right");
    replay(document.querySelector("#destinationLanguage"), "swap-from-left");
  });

  // Progreso basado únicamente en el contador ya generado por app.js.
  const counter = document.querySelector("#sequenceCounter");
  const fill = document.querySelector("#sequenceProgressBar");
  const strip = document.querySelector("#sequenceStrip");
  if (counter && fill) {
    const refresh = () => {
      const [, step = "0", total = "0"] = counter.textContent.match(/(\d+)\s*\/\s*(\d+)/) || [];
      const current = Number(step);
      const length = Number(total);
      fill.style.width = `${length ? Math.min(100, current / length * 100) : 0}%`;
      // Mantiene visible la letra activa sin desplazar toda la página.
      const active = strip?.querySelector(".active");
      if (active) {
        const s = strip.getBoundingClientRect();
        const a = active.getBoundingClientRect();
        strip.scrollBy({
          left: a.left - s.left - (s.width - a.width) / 2,
          behavior: reduceMotion.matches ? "auto" : "smooth",
        });
      }
    };
    new MutationObserver(() => queueMicrotask(refresh))
      .observe(counter, { childList: true, subtree: true, characterData: true });
    refresh();
  }

  const sourceText = document.querySelector("#sourceText");
  const charCount = document.querySelector("#charCount");
  sourceText?.addEventListener("input", () => {
    charCount?.classList.toggle("count-active", Boolean(sourceText.value.length));
  });

  const letter = document.querySelector("#recognizedChar");
  if (letter) {
    let previous = letter.textContent;
    new MutationObserver(() => {
      const current = letter.textContent;
      letter.classList.toggle("is-word", current.length > 2);
      if (current === previous) return;
      previous = current;
      if (current !== "—") replay(letter, "letter-celebrate");
    }).observe(letter, { childList: true, characterData: true, subtree: true });
  }

  // Cabecera: compacta al bajar, enlace activo según la sección visible e indicador deslizante.
  const header = document.querySelector(".site-header");
  const nav = document.querySelector(".header-nav");
  const indicator = nav?.querySelector(".nav-indicator");
  const links = Array.from(document.querySelectorAll(".header-nav .nav-link"));
  const sections = links.map((link) => document.querySelector(link.getAttribute("href"))).filter(Boolean);
  let currentId = "";
  const moveIndicator = (link) => {
    if (!indicator || !link) return;
    indicator.style.width = `${link.offsetWidth}px`;
    indicator.style.transform = `translateX(${link.offsetLeft}px)`;
  };
  let pending = false;
  const onScroll = () => {
    pending = false;
    header?.classList.toggle("is-compact", window.scrollY > 24);
    if (!sections.length) return;
    const line = window.innerHeight * 0.4;
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
    let active = sections[0];
    for (const section of sections) if (section.getBoundingClientRect().top <= line) active = section;
    if (atBottom) active = sections[sections.length - 1];
    const id = `#${active.id}`;
    if (id === currentId) return;
    currentId = id;
    links.forEach((link) => {
      const on = link.getAttribute("href") === id;
      link.classList.toggle("active", on);
      if (on) { link.setAttribute("aria-current", "page"); moveIndicator(link); }
      else link.removeAttribute("aria-current");
    });
  };
  window.addEventListener("scroll", () => {
    if (pending) return;
    pending = true;
    window.requestAnimationFrame(onScroll);
  }, { passive: true });
  window.addEventListener("resize", () => moveIndicator(links.find((l) => l.classList.contains("active"))));
  document.fonts?.ready.then(() => moveIndicator(links.find((l) => l.classList.contains("active"))));
  onScroll();
})();

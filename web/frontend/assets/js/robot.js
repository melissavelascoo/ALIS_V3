"use strict";

/* Robot ALIS animado.
 * Solo interfaz: lee el estado visible del traductor (#recognizedChar, botón de dirección)
 * pero no toca cámara, red ni la lógica de app.js.
 */
(function alisRobot() {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NS = "http://www.w3.org/2000/svg";

  // ---------- Dibujo (viewBox 240 x 360) ----------
  // Guantes redondeados, como en el logo.
  const handSVG = `
    <g data-shape="open">
      <rect x="-23" y="-1" width="11" height="20" rx="5.5" transform="rotate(42 -17 4)"/>
      <rect x="-14" y="-5" width="29" height="36" rx="14"/>
      <path d="M-5 21 v9 M4 21 v9" fill="none" stroke-width="3.5"/>
    </g>
    <g data-shape="fist" style="display:none">
      <rect x="-15" y="-4" width="30" height="28" rx="13"/>
      <path d="M-15 10 q10 5 18 -3" fill="none" stroke-width="3.5"/>
    </g>
    <g data-shape="point" style="display:none">
      <rect x="-5" y="14" width="10" height="24" rx="5"/>
      <rect x="-15" y="-4" width="30" height="26" rx="13"/>
      <path d="M-15 9 q10 5 18 -3" fill="none" stroke-width="3.5"/>
    </g>`;

  function robotMarkup(sit) {
    const leg = (side, x) => sit
      ? `<g data-part="leg${side}">
           <g data-part="shin${side}">
             <rect x="${x - 10}" y="268" width="20" height="36" rx="10"/>
             <ellipse cx="${x}" cy="308" rx="15" ry="12"/>
           </g>
           <ellipse cx="${x}" cy="264" rx="17" ry="13"/>
         </g>`
      : `<g data-part="leg${side}">
           <rect x="${x - 12}" y="256" width="24" height="48" rx="12"/>
           <g data-part="shin${side}">
             <rect x="${x - 11}" y="298" width="22" height="42" rx="11"/>
             <ellipse cx="${x + (side === "L" ? -6 : 6)}" cy="344" rx="22" ry="12"/>
           </g>
         </g>`;
    const arm = (side, x) => `
      <g data-part="arm${side}">
        <rect x="${x - 11}" y="178" width="22" height="48" rx="11"/>
        <g data-part="fore${side}">
          <rect x="${x - 10}" y="216" width="20" height="44" rx="10"/>
          <g transform="translate(${x} 262)${side === "R" ? " scale(-1 1)" : ""}"><g data-part="hand${side}">${handSVG}</g></g>
        </g>
      </g>`;
    return `
    <svg viewBox="0 0 240 360" xmlns="${NS}" aria-hidden="true" focusable="false">
      <ellipse class="robot-shadow" cx="120" cy="${sit ? 300 : 352}" rx="70" ry="9"/>
      <g data-part="body" fill="#fff" stroke="#081b35" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">
        ${leg("L", sit ? 100 : 104)}${leg("R", sit ? 140 : 136)}
        <rect x="80" y="166" width="80" height="102" rx="36"/>
        <ellipse cx="120" cy="222" rx="22" ry="26" fill="#eaf1f8" stroke="none"/>
        <rect x="108" y="148" width="24" height="24" rx="8"/>
        <g data-part="head">
          <path d="M120 60 L132 30" fill="none"/>
          <circle cx="136" cy="22" r="13"/>
          <ellipse cx="50" cy="108" rx="15" ry="24"/>
          <ellipse cx="190" cy="108" rx="15" ry="24"/>
          <rect x="54" y="52" width="132" height="104" rx="50"/>
          <rect x="72" y="72" width="96" height="66" rx="32" fill="#081b35"/>
          <g data-part="eyes" fill="none" stroke="#fff" stroke-width="5">
            <path d="M90 110 q11 -15 22 0"/><path d="M128 110 q11 -15 22 0"/>
          </g>
          <path d="M108 118 h24 q0 15 -12 15 q-12 0 -12 -15z" fill="#fff" stroke="none"/>
          <path d="M83 127 l5 -3 M90 127 l5 -3 M145 127 l5 -3 M152 127 l5 -3" fill="none" stroke="#fff" stroke-width="2.5"/>
          <g data-part="spark" fill="none" stroke="#72e2da" stroke-width="5">
            <path d="M196 46 l-8 16"/><path d="M216 60 l-16 10"/>
          </g>
        </g>
        ${arm("L", 84)}${arm("R", 156)}
      </g>
    </svg>`;
  }

  // ---------- Esqueleto ----------
  const REST = { x: 0, bob: 0, head: 0, lS: 10, lE: -6, rS: -10, rE: 6, lH: 0, lK: 0, rH: 0, rK: 0, spark: 0 };

  function createRig(host, sit) {
    host.insertAdjacentHTML("beforeend", robotMarkup(sit));
    const q = (n) => host.querySelector(`[data-part="${n}"]`);
    const p = {
      body: q("body"), head: q("head"), spark: q("spark"),
      armL: q("armL"), foreL: q("foreL"), handL: q("handL"),
      armR: q("armR"), foreR: q("foreR"), handR: q("handR"),
      legL: q("legL"), shinL: q("shinL"), legR: q("legR"), shinR: q("shinR"),
    };
    const pose = { ...REST };
    const knee = sit ? 266 : 300;
    const hipL = sit ? 100 : 104;
    const hipR = sit ? 140 : 136;
    const apply = () => {
      p.body.setAttribute("transform", `translate(0 ${pose.bob.toFixed(2)})`);
      p.head.setAttribute("transform", `rotate(${pose.head.toFixed(2)} 120 156)`);
      p.armL.setAttribute("transform", `rotate(${pose.lS.toFixed(2)} 84 184)`);
      p.foreL.setAttribute("transform", `rotate(${pose.lE.toFixed(2)} 84 220)`);
      p.armR.setAttribute("transform", `rotate(${pose.rS.toFixed(2)} 156 184)`);
      p.foreR.setAttribute("transform", `rotate(${pose.rE.toFixed(2)} 156 220)`);
      p.legL.setAttribute("transform", `rotate(${pose.lH.toFixed(2)} ${hipL} 262)`);
      p.shinL.setAttribute("transform", `rotate(${pose.lK.toFixed(2)} ${hipL} ${knee})`);
      p.legR.setAttribute("transform", `rotate(${pose.rH.toFixed(2)} ${hipR} 262)`);
      p.shinR.setAttribute("transform", `rotate(${pose.rK.toFixed(2)} ${hipR} ${knee})`);
      p.spark.style.opacity = pose.spark.toFixed(2);
    };
    const hand = (side, shape) => {
      host.querySelectorAll(`[data-part="hand${side}"] [data-shape]`).forEach((g) => {
        g.style.display = g.dataset.shape === shape ? "" : "none";
      });
    };
    apply();
    return { host, pose, apply, hand };
  }

  const ease = (t) => (t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const wait = (ms, run) => new Promise((resolve, reject) => {
    const id = window.setTimeout(() => (run.alive ? resolve() : reject(run)), ms);
    run.timers.push(id);
  });

  // Interpola desde la pose actual hasta "target"; "extra(t)" permite añadir ciclos (caminar).
  function tween(rig, target, ms, run, extra) {
    return new Promise((resolve, reject) => {
      const from = { ...rig.pose };
      const start = performance.now();
      const frame = (now) => {
        if (!run.alive) return reject(run);
        const t = Math.min(1, (now - start) / ms);
        const k = extra ? t : ease(t);
        for (const key of Object.keys(target)) rig.pose[key] = from[key] + (target[key] - from[key]) * k;
        if (extra) extra(t, now - start);
        rig.apply();
        if (t < 1) run.raf = requestAnimationFrame(frame);
        else resolve();
      };
      run.raf = requestAnimationFrame(frame);
    });
  }

  const newRun = () => ({ alive: true, timers: [], raf: 0 });
  const stopRun = (run) => {
    if (!run) return;
    run.alive = false;
    run.timers.forEach(clearTimeout);
    cancelAnimationFrame(run.raf);
  };

  function srcForLetter(ch) {
    const code = ch.charCodeAt(0);
    if (ch === "J" || code < 65 || code > 90) return null;
    const n = code >= 75 ? code - 64 : code - 63;
    return `/assets/img/alfabeto%20lsb/${String(n).padStart(2, "0")}.png`;
  }

  // ---------- Robot del inicio ----------
  const heroHost = document.querySelector("#heroRobot");
  const caption = document.querySelector("#signCaption");
  const bubble = document.querySelector("#signBubble");
  const seatHost = document.querySelector("#seatRobot");
  if (!heroHost || !caption || !bubble || !seatHost) return;

  const hero = createRig(heroHost, false);
  const words = Array.from(caption.children);
  const bubbleImg = bubble.querySelector("img");
  const bubbleLetter = bubble.querySelector("strong");
  let heroRun = null;
  let introPlayed = false;

  const setWord = (index) => words.forEach((w, i) => {
    w.classList.toggle("is-done", i < index);
    w.classList.toggle("is-active", i === index);
  });
  const showLetter = (ch) => {
    bubble.hidden = false;
    const src = srcForLetter(ch);
    bubbleLetter.textContent = ch;
    bubbleLetter.hidden = Boolean(src);
    bubbleImg.hidden = !src;
    if (src) {
      bubbleImg.onerror = () => { bubbleImg.hidden = true; bubbleLetter.hidden = false; };
      bubbleImg.src = src;
    }
    bubble.classList.remove("pop");
    void bubble.offsetWidth;
    bubble.classList.add("pop");
  };
  const placeX = (x) => { heroHost.style.transform = `translateX(calc(-50% + ${x.toFixed(1)}px))`; };

  const walk = (fromX, toX, ms, r) => tween(hero, { lS: 10, rS: -10, lE: -6, rE: 6 }, ms, r, (t, elapsed) => {
    const phase = elapsed / 560 * Math.PI * 2;
    const s = Math.sin(phase);
    const fade = Math.min(1, (1 - t) * 6);
    hero.pose.lH = 20 * s * fade; hero.pose.rH = -20 * s * fade;
    hero.pose.lK = Math.max(0, -26 * s) * fade; hero.pose.rK = Math.max(0, 26 * s) * fade;
    hero.pose.lS = 10 - 16 * s * fade; hero.pose.rS = -10 - 16 * s * fade;
    hero.pose.bob = -Math.abs(Math.cos(phase)) * 6 * fade;
    hero.pose.head = 3 * s * fade;
    placeX(fromX + (toX - fromX) * (1 - Math.pow(1 - t, 2)));
  });

  function heroIdle(r) {
    const start = performance.now();
    const frame = (now) => {
      if (!r.alive) return;
      const t = (now - start) / 1000;
      hero.pose.bob = Math.sin(t * 2) * 1.5;
      hero.pose.head = Math.sin(t * 0.9) * 3;
      hero.apply();
      r.raf = requestAnimationFrame(frame);
    };
    r.raf = requestAnimationFrame(frame);
  }

  // short = solo entra caminando y saluda (al volver al inicio).
  async function perform(short = false) {
    stopRun(heroRun);
    const r = (heroRun = newRun());
    heroHost.style.visibility = "";
    bubble.hidden = true;
    if (!short) setWord(-1);
    Object.assign(hero.pose, REST);
    hero.hand("L", "open"); hero.hand("R", "open");
    hero.apply();
    try {
      const stage = heroHost.parentElement.getBoundingClientRect().width;
      await walk(-(stage / 2 + 160), 0, short ? 1800 : 2600, r);
      await tween(hero, { ...REST }, 300, r);
      await wait(250, r);

      if (!short) {
        // HOLA: mano abierta desde la frente hacia afuera, dos veces
        setWord(0);
        await tween(hero, { rS: -168, rE: -28, head: -4, spark: 1 }, 450, r);
        for (let i = 0; i < 2; i += 1) {
          await tween(hero, { rS: -140, rE: -4 }, 300, r);
          await tween(hero, { rS: -168, rE: -28 }, 260, r);
        }
        await tween(hero, { rS: -140, rE: -4, spark: 0 }, 280, r);

        // MI: mano plana sobre el pecho
        setWord(1);
        await tween(hero, { rS: 24, rE: 108, head: 4 }, 450, r);
        await tween(hero, { bob: 2 }, 180, r);
        await tween(hero, { bob: 0 }, 180, r);
        await wait(250, r);

        // NOMBRE: ambas manos al centro, dos toques
        setWord(2);
        hero.hand("L", "point"); hero.hand("R", "point");
        // Codos abajo junto al cuerpo; las manos se encuentran al frente, la derecha sobre la izquierda.
        await tween(hero, { lS: 8, lE: -91, rS: -8, rE: 92, head: 2 }, 450, r);
        for (let i = 0; i < 2; i += 1) {
          await tween(hero, { rE: 104, bob: 1 }, 170, r);
          await tween(hero, { rE: 92, bob: 0 }, 170, r);
        }

        // ES: desde el mentón hacia adelante
        setWord(3);
        hero.hand("L", "open");
        await tween(hero, { lS: 10, lE: -6, rS: -28, rE: 178, head: -3 }, 420, r);
        await tween(hero, { rS: -52, rE: 150 }, 380, r);
        await wait(200, r);

        // ALIS: deletreo junto a la mano levantada
        setWord(4);
        hero.hand("R", "fist");
        await tween(hero, { rS: -112, rE: -68, head: 6 }, 420, r);
        const shapes = { A: "fist", L: "point", I: "point", S: "fist" };
        for (const ch of "ALIS") {
          hero.hand("R", shapes[ch]);
          showLetter(ch);
          await tween(hero, { bob: -3 }, 160, r);
          await tween(hero, { bob: 0 }, 160, r);
          await wait(420, r);
        }
        setWord(5);
        introPlayed = true;
        await wait(500, r);
        bubble.hidden = true;
      }

      // Saludo y reposo
      hero.hand("R", "open");
      await tween(hero, { rS: -150, rE: -10, head: 0, spark: 1 }, 380, r);
      for (let i = 0; i < 2; i += 1) {
        await tween(hero, { rE: -34 }, 220, r);
        await tween(hero, { rE: 6 }, 220, r);
      }
      await tween(hero, { ...REST }, 500, r);
      heroIdle(r);
    } catch (e) {
      if (e !== r) throw e;
    }
  }

  // ---------- Robot sentado sobre el traductor ----------
  const wrap = seatHost.parentElement;
  const translatorBox = wrap.querySelector(".translator");
  // Se ancla a la esquina superior derecha del recuadro del traductor, sea cual sea su ancho.
  const placeSeat = () => {
    if (!translatorBox) return;
    const inset = Math.min(72, Math.max(20, translatorBox.offsetWidth * 0.06));
    seatHost.style.right = "auto";
    seatHost.style.left = `${translatorBox.offsetLeft + translatorBox.offsetWidth - seatHost.offsetWidth - inset}px`;
  };
  placeSeat();
  window.addEventListener("resize", placeSeat);
  if (translatorBox && "ResizeObserver" in window) new ResizeObserver(placeSeat).observe(translatorBox);
  const seatRig = createRig(seatHost, true);
  const SEAT = { ...REST, lS: 34, lE: -26, rS: -34, rE: 26 };
  Object.assign(seatRig.pose, SEAT);
  seatRig.apply();
  let seatAction = null;
  let seatLooping = false;

  const seatLoop = () => {
    const start = performance.now();
    const frame = (now) => {
      if (!document.hidden && seatHost.classList.contains("is-seated")) {
        const t = (now - start) / 1000;
        seatRig.pose.lK = Math.sin(t * 2.6) * 14;
        seatRig.pose.rK = Math.sin(t * 2.6 + Math.PI) * 14;
        if (!seatAction) {
          seatRig.pose.head = Math.sin(t * 0.8) * 4;
          seatRig.pose.bob = Math.sin(t * 1.6) * 1;
        }
        seatRig.apply();
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  };

  const react = async (kind) => {
    if (reduceMotion || !seatHost.classList.contains("is-seated")) return;
    stopRun(seatAction);
    const r = (seatAction = newRun());
    try {
      if (kind === "cheer") {
        seatRig.hand("L", "open"); seatRig.hand("R", "open");
        await tween(seatRig, { lS: 150, lE: 10, rS: -150, rE: -10, bob: -10, spark: 1 }, 260, r);
        await tween(seatRig, { bob: 0 }, 220, r);
        await wait(300, r);
      } else {
        await tween(seatRig, { head: kind === "left" ? -14 : 14 }, 300, r);
        await wait(500, r);
      }
      await tween(seatRig, { ...SEAT, lK: seatRig.pose.lK, rK: seatRig.pose.rK, spark: 0 }, 420, r);
    } catch (e) {
      if (e !== r) throw e;
      return;
    }
    seatAction = null;
  };

  // drop = cae desde arriba; si viene del salto, solo amortigua el aterrizaje.
  const revealTranslator = () => wrap.querySelector("[data-reveal]")?.classList.add("is-visible");
  const seat = (drop) => {
    revealTranslator();
    seatHost.classList.remove("is-seated", "no-drop", "land-soft");
    void seatHost.offsetWidth;
    if (!drop) seatHost.classList.add("no-drop", "land-soft");
    seatHost.classList.add("is-seated");
    Object.assign(seatRig.pose, SEAT);
    seatRig.apply();
    if (!reduceMotion && !seatLooping) { seatLooping = true; seatLoop(); }
  };
  const unseat = () => seatHost.classList.remove("is-seated", "no-drop", "land-soft");

  const letter = document.querySelector("#recognizedChar");
  if (letter) {
    new MutationObserver(() => {
      if (letter.textContent.trim() && letter.textContent.trim() !== "—") void react("cheer");
    }).observe(letter, { childList: true, characterData: true, subtree: true });
  }
  let flip = false;
  document.querySelector("#switchDirectionBtn")?.addEventListener("click", () => {
    flip = !flip;
    void react(flip ? "right" : "left");
  });
  document.querySelector("#processTextBtn")?.addEventListener("click", () => void react("cheer"));

  // ---------- Un solo robot: vive en el inicio o sentado en el traductor ----------
  const heroSection = document.querySelector("#inicio");
  let place = "hero";
  let flying = false;

  if (reduceMotion) {
    setWord(5);
    placeX(0);
    seat(false);
    return;
  }

  placeX(-2000);
  heroHost.addEventListener("click", () => void perform(false));

  const scrollTargetFor = () => {
    const top = wrap.getBoundingClientRect().top + window.scrollY - 230;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    return Math.max(0, Math.min(max, top));
  };

  async function jumpToTranslator() {
    flying = true;
    stopRun(heroRun);
    const r = newRun();
    bubble.hidden = true;
    try {
      // Se agacha para tomar impulso.
      hero.hand("L", "open"); hero.hand("R", "open");
      await tween(hero, { bob: 12, lS: 34, rS: -34, lE: -10, rE: 10, lH: -8, rH: 8, lK: 18, rK: -18, head: 0 }, 200, r);
    } catch (e) { if (e !== r) throw e; }

    const from = heroHost.getBoundingClientRect();
    revealTranslator();

    // Se arma completo (tamaño y posición) antes de insertarlo, para que nunca aparezca en la esquina.
    const flyer = document.createElement("div");
    flyer.className = "alis-flyer";
    flyer.setAttribute("aria-hidden", "true");
    flyer.style.width = `${from.width}px`;
    flyer.style.height = `${from.width * 1.5}px`;
    flyer.style.transform = `translate(${from.left}px, ${from.top}px)`;
    const fr = createRig(flyer, false);
    Object.assign(fr.pose, { ...REST, lS: 150, lE: 12, rS: -150, rE: -12, lH: 14, rH: -14, lK: -24, rK: 24, spark: 1 });
    fr.apply();
    flyer.querySelector(".robot-shadow").style.display = "none";
    document.body.appendChild(flyer);
    heroHost.style.visibility = "hidden";
    unseat();

    const startY = window.scrollY;
    const endY = scrollTargetFor();
    const DURATION = 1500;
    const ARC = Math.min(260, window.innerHeight * 0.3);
    const startT = performance.now();

    await new Promise((resolve) => {
      const frame = (now) => {
        const t = Math.min(1, (now - startT) / DURATION);
        const e = ease(t);
        window.scrollTo({ top: startY + (endY - startY) * e, behavior: "instant" });
        const to = seatHost.getBoundingClientRect();
        const w = from.width + (to.width - from.width) * e;
        const x = from.left + (to.left - from.left) * e;
        const y = from.top + (to.top - from.top) * e - Math.sin(Math.PI * t) * ARC;
        const spin = t < .85 ? -360 * ease(Math.min(1, t / .85)) : 0;
        flyer.style.width = `${w}px`;
        flyer.style.height = `${w * 1.5}px`;
        flyer.style.transform = `translate(${x}px, ${y}px) rotate(${spin}deg)`;
        // Al final cambia a la postura de sentado.
        const k = Math.max(0, (t - .7) / .3);
        fr.pose.lS = 150 + (SEAT.lS - 150) * k; fr.pose.rS = -150 + (SEAT.rS + 150) * k;
        fr.pose.lE = 12 + (SEAT.lE - 12) * k; fr.pose.rE = -12 + (SEAT.rE + 12) * k;
        fr.pose.spark = 1 - k;
        fr.apply();
        if (t < 1) requestAnimationFrame(frame);
        else resolve();
      };
      requestAnimationFrame(frame);
    });

    flyer.remove();
    seat(false);
    place = "seat";
    flying = false;
    if (window.location.hash !== "#traductor") history.replaceState(null, "", "#traductor");
  }

  document.querySelectorAll('a.hero-start[href="#traductor"], .header-nav a[href="#traductor"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      if (flying) { event.preventDefault(); return; }
      if (place !== "hero" || heroHost.style.visibility === "hidden") return;
      event.preventDefault();
      void jumpToTranslator();
    });
  });

  // Si la persona se desplaza sin el botón, el robot igual cambia de lugar.
  const ratios = { hero: 1, wrap: 0 };
  const decide = () => {
    if (flying) return;
    if (ratios.hero >= 0.5 && place === "seat") {
      unseat();
      place = "hero";
      void perform(!introPlayed ? false : true);
    } else if (ratios.hero < 0.5 && ratios.wrap >= 0.2 && place === "hero") {
      stopRun(heroRun);
      heroHost.style.visibility = "hidden";
      seat(true);
      place = "seat";
    }
  };
  const io = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      ratios[entry.target === heroSection ? "hero" : "wrap"] = entry.intersectionRatio;
    }
    decide();
  }, { threshold: [0, .2, .35, .5, .65, .8, 1] });
  io.observe(heroSection);
  io.observe(wrap);

  void perform(false);
})();

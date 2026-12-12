// Enhance the static list only on the home page.
(() => {
  const section = document.querySelector(".lattice-home .features");
  if (!section || !Element.prototype.animate || !window.ResizeObserver) return;
  const list = section.querySelector(".cards > ul");
  const controls = section.querySelector(".feature-controls");
  const [previous, toggle, next] = controls.querySelectorAll("button");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let paused = reduced.matches;
  let visible = false;
  let moving = false;
  let timer;

  function schedule() {
    clearTimeout(timer);
    if (paused || !visible || document.hidden || list.matches(":hover, :focus-within")) return;
    timer = setTimeout(() => move(1), 5500);
  }

  function pause(value) {
    paused = value;
    toggle.textContent = value ? "Play" : "Pause";
    toggle.setAttribute("aria-label", value ? "Start rotation" : "Pause rotation");
    schedule();
  }

  function updateLinks() {
    const count = Number(getComputedStyle(list).getPropertyValue("--visible"));
    Array.from(list.children).forEach((card, index) => {
      card.inert = index >= count;
    });
  }

  async function move(direction) {
    if (moving) return;
    moving = true;
    clearTimeout(timer);
    const step = list.children[1].offsetLeft - list.children[0].offsetLeft;
    if (direction < 0) list.prepend(list.lastElementChild);
    if (!reduced.matches) {
      const frames = [0, -step].map(x => ({ transform: `translateX(${x}px)` }));
      await list.animate(direction > 0 ? frames : frames.reverse(), {
        duration: 440, easing: "cubic-bezier(.22,.68,.28,1)"
      }).finished;
    }
    if (direction > 0) list.append(list.firstElementChild);
    updateLinks();
    moving = false;
    schedule();
  }

  controls.hidden = false;
  section.classList.add("rotating");
  previous.onclick = () => move(-1);
  next.onclick = () => move(1);
  toggle.onclick = () => pause(!paused);
  list.addEventListener("focusin", () => pause(true));
  list.addEventListener("mouseenter", schedule);
  list.addEventListener("mouseleave", schedule);
  document.addEventListener("visibilitychange", schedule);
  reduced.addEventListener("change", () => pause(reduced.matches));

  let start;
  list.addEventListener("touchstart", e => {
    start = e.touches[0];
    clearTimeout(timer);
  }, { passive: true });
  list.addEventListener("touchend", e => {
    const dx = e.changedTouches[0].clientX - start.clientX;
    const dy = e.changedTouches[0].clientY - start.clientY;
    if (Math.abs(dx) > Math.max(40, Math.abs(dy))) {
      pause(true);
      move(dx < 0 ? 1 : -1);
    } else schedule();
  });
  new ResizeObserver(updateLinks).observe(list);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    schedule();
  }, { threshold: 0.4 }).observe(section);
  pause(paused);
})();

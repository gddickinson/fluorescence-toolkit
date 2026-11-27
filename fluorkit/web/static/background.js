// Faint fluorescent puncta that flash and fade like calcium transients or blinking single molecules (green and
// magenta channels, white where both coincide). Cheap: ~12 fps, 46 dots, paused when the tab is hidden; off under
// prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const cols = ['--accent', '--accent2'].map(v => css.getPropertyValue(v).trim() || '#3dff8f');
  const dots = Array.from({ length: 46 }, (_, i) => ({ x: Math.random(), y: Math.random(), c: cols[i % 2],
    r: 1.6 + Math.random() * 2.2, t0: Math.random() * 8000, period: 5000 + Math.random() * 9000, tau: 500 + Math.random() * 900 }));
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 80) return;
    last = t;
    g.clearRect(0, 0, canvas.width, canvas.height);
    for (const d of dots) {
      const ph = (t + d.t0) % d.period;            // fast rise, exponential decay: a transient
      const a = 0.08 + 0.42 * (ph < 120 ? ph / 120 : Math.exp(-(ph - 120) / d.tau));
      const x = d.x * canvas.width, y = d.y * canvas.height;
      const grd = g.createRadialGradient(x, y, 0, x, y, d.r * 4);
      grd.addColorStop(0, d.c); grd.addColorStop(1, 'transparent');
      g.globalAlpha = a; g.fillStyle = grd;
      g.beginPath(); g.arc(x, y, d.r * 4, 0, 6.283); g.fill();
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}

type Router = { push: (href: string) => void };

/** Longest the old screen is held while the next one loads. */
const LONGEST_WAIT_MS = 1500;

/**
 * Go to another screen, letting elements that share a view-transition-name glide to their new place.
 * Falls back to a plain navigation where the browser cannot do that.
 */
export function pushWithTransition(router: Router, href: string): void {
  if (!document.startViewTransition) {
    router.push(href);
    return;
  }
  document.startViewTransition(
    () =>
      new Promise<void>((resolve) => {
        const started = performance.now();
        router.push(href);
        const check = () => {
          if (window.location.pathname === href || performance.now() - started > LONGEST_WAIT_MS) {
            // One more frame, so the new screen has been drawn
            setTimeout(resolve, 60);
          } else {
            setTimeout(check, 30);
          }
        };
        check();
      })
  );
}

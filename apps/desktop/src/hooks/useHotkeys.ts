import { useEffect } from 'react';

export interface HotkeyHandlers {
  onFocusSearch: () => void;
  onPrevAsset: () => void;
  onNextAsset: () => void;
  onRate: (stars: number) => void;
  onExtractFrame: () => void;
  onEscape: () => void;
}

/** Studio keyboard shortcuts inspired by pro NLEs & legacy Atujii UX. */
export function useHotkeys(handlers: HotkeyHandlers) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      if (e.key === 'Escape') {
        handlers.onEscape();
        return;
      }

      if (inInput) return;

      if (e.key === '/') {
        e.preventDefault();
        handlers.onFocusSearch();
      } else if (e.key === 'ArrowRight' || e.key === 'j') {
        e.preventDefault();
        handlers.onNextAsset();
      } else if (e.key === 'ArrowLeft' || e.key === 'k') {
        e.preventDefault();
        handlers.onPrevAsset();
      } else if (e.key >= '1' && e.key <= '5' && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        handlers.onRate(Number(e.key));
      } else if ((e.key === 'e' || e.key === 'E') && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        handlers.onExtractFrame();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handlers]);
}

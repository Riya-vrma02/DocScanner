/**
 * Find-in-PDF: all matches of a word or sentence, with highlight boxes, like WhatsApp's chat search.
 * Pure functions (no React), so the logic is easy to test.
 *
 * Words come from PdfTools.extractText / ocrPage as [text, x0, y0, x1, y1], boxes as fractions (0..1)
 * of the displayed page, top-left origin.
 */
export type PdfWord = [string, number, number, number, number];

export interface Rect { x0: number; y0: number; x1: number; y1: number }

export interface Match {
  page: number;
  /** One box per line the match covers (fractions of the page). */
  rects: Rect[];
}

export interface PageIndex {
  words: PdfWord[];
  /** Searchable text: the page's words joined by single spaces, case- and accent-folded. */
  folded: string;
  /** Start offset of each word in `folded`. */
  starts: number[];
}

/** Folds one character for matching (lower case, no accents, plain quotes); always 1 char in, 1 char out. */
function foldChar(c: string): string {
  let r = c.toLowerCase();
  if (r.length !== 1) r = c;
  try {
    const d = r.normalize('NFD');
    if (d.length > 1 && /[̀-ͯ]/.test(d.slice(1))) r = d[0];
  } catch {
    // normalize() unavailable: keep accents
  }
  if (r === '’' || r === '‘' || r === '`') r = "'";
  else if (r === '“' || r === '”') r = '"';
  else if (r === '–' || r === '—') r = '-';
  else if (r === ' ') r = ' ';
  return r;
}

export function fold(s: string): string {
  let out = '';
  for (let i = 0; i < s.length; i++) out += foldChar(s[i]);
  return out;
}

export function indexPage(words: PdfWord[]): PageIndex {
  const starts: number[] = [];
  let folded = '';
  for (let k = 0; k < words.length; k++) {
    if (k > 0) folded += ' ';
    starts.push(folded.length);
    folded += fold(words[k][0]);
  }
  return { words, folded, starts };
}

/** First word whose range reaches past offset `pos` (binary search). */
function wordAt(starts: number[], pos: number): number {
  let lo = 0, hi = starts.length - 1, ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (starts[mid] <= pos) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

/** Joins the per-word boxes of one match into one box per line. */
function mergeRects(rs: Rect[]): Rect[] {
  const out: Rect[] = [];
  for (const r of rs) {
    const last = out[out.length - 1];
    if (last) {
      const h = Math.max(last.y1 - last.y0, r.y1 - r.y0);
      const sameLine = Math.abs((last.y0 + last.y1) / 2 - (r.y0 + r.y1) / 2) < 0.5 * h;
      if (sameLine && r.x0 - last.x1 < 3 * h && r.x0 > last.x0) {
        last.x0 = Math.min(last.x0, r.x0); last.y0 = Math.min(last.y0, r.y0);
        last.x1 = Math.max(last.x1, r.x1); last.y1 = Math.max(last.y1, r.y1);
        continue;
      }
    }
    out.push({ ...r });
  }
  return out;
}

/**
 * Every match of `query` (case- and accent-insensitive; spaces match across line ends) in page order.
 * `pages[i]` is null for a page whose text isn't known yet.
 */
export function searchPdf(pages: (PageIndex | null)[], query: string, limit = 2000): Match[] {
  const q = fold(query.trim().replace(/\s+/g, ' '));
  if (!q) return [];
  const out: Match[] = [];
  for (let p = 0; p < pages.length; p++) {
    const ix = pages[p];
    if (!ix || !ix.folded) continue;
    let s = ix.folded.indexOf(q);
    while (s >= 0) {
      const e = s + q.length;
      const rects: Rect[] = [];
      for (let k = wordAt(ix.starts, s); k < ix.words.length && ix.starts[k] < e; k++) {
        const w = ix.words[k];
        const ws = ix.starts[k], we = ws + w[0].length;
        const a = Math.max(s, ws), b = Math.min(e, we);
        if (b <= a) continue;
        // part of a word ("ing" in "learning"): share the box by character position
        const len = Math.max(1, w[0].length);
        const f0 = (a - ws) / len, f1 = (b - ws) / len;
        rects.push({ x0: w[1] + (w[3] - w[1]) * f0, y0: w[2], x1: w[1] + (w[3] - w[1]) * f1, y1: w[4] });
      }
      if (rects.length) out.push({ page: p, rects: mergeRects(rects) });
      if (out.length >= limit) return out;
      s = ix.folded.indexOf(q, e);
    }
  }
  return out;
}
/**
 * Works out which pages go into which file when splitting a PDF.
 * Page numbers here are 1-based, as the user types them.
 */
export type SplitMode = 'every' | 'parts' | 'ranges';

export interface SplitPart {
  /** 1-based page numbers, in order. */
  pages: number[];
  /** "1-3", "4", "5-10" */
  label: string;
}

export interface SplitPlan {
  parts: SplitPart[];
  error: string | null;
}

function label(pages: number[]): string {
  if (!pages.length) return '';
  // consecutive runs: 1,2,3,7 -> "1-3, 7"
  const runs: string[] = [];
  let a = pages[0], b = pages[0];
  for (let i = 1; i <= pages.length; i++) {
    const p = pages[i];
    if (p === b + 1) { b = p; continue; }
    runs.push(a === b ? `${a}` : `${a}-${b}`);
    a = b = p;
  }
  return runs.join(', ');
}

function part(pages: number[]): SplitPart {
  return { pages, label: label(pages) };
}

/** Every `n` pages: 10 pages, n = 3 -> 1-3, 4-6, 7-9, 10. */
export function everyN(total: number, n: number): SplitPlan {
  if (!Number.isInteger(n) || n < 1) return { parts: [], error: 'Enter how many pages each file should have.' };
  if (n >= total) return { parts: [], error: `The PDF has only ${total} page${total === 1 ? '' : 's'}; choose a number below ${total}.` };
  const parts: SplitPart[] = [];
  for (let s = 1; s <= total; s += n) {
    const pages: number[] = [];
    for (let p = s; p <= Math.min(total, s + n - 1); p++) pages.push(p);
    parts.push(part(pages));
  }
  return { parts, error: null };
}

/** Into `k` files of (nearly) equal size: 10 pages, k = 3 -> 1-4, 5-7, 8-10. */
export function intoK(total: number, k: number): SplitPlan {
  if (!Number.isInteger(k) || k < 2) return { parts: [], error: 'Enter how many files you want (2 or more).' };
  if (k > total) return { parts: [], error: `The PDF has only ${total} page${total === 1 ? '' : 's'}, so it can make at most ${total} files.` };
  const parts: SplitPart[] = [];
  const base = Math.floor(total / k), extra = total % k;
  let p = 1;
  for (let i = 0; i < k; i++) {
    const size = base + (i < extra ? 1 : 0);
    const pages: number[] = [];
    for (let j = 0; j < size; j++) pages.push(p++);
    parts.push(part(pages));
  }
  return { parts, error: null };
}

/**
 * Typed ranges, one file each: "1-3, 4, 5-10". Also accepts "8-" (to the end), "–" dashes and
 * spaces or semicolons between ranges. Pages may appear in several files.
 */
export function ranges(total: number, text: string): SplitPlan {
  const tokens = text.replace(/[–—]/g, '-').split(/[,;\s]+/).map((t) => t.trim()).filter(Boolean);
  if (!tokens.length) return { parts: [], error: 'Type page ranges, for example 1-3, 4, 5-10.' };
  const parts: SplitPart[] = [];
  for (const t of tokens) {
    const m = /^(\d+)(?:-(\d*))?$/.exec(t);
    if (!m) return { parts: [], error: `"${t}" isn't a page range. Use numbers like 1-3 or 4.` };
    const a = parseInt(m[1], 10);
    const b = m[2] === undefined ? a : m[2] === '' ? total : parseInt(m[2], 10);
    if (a < 1 || b < 1) return { parts: [], error: 'Pages start at 1.' };
    if (a > total || b > total) return { parts: [], error: `"${t}": the PDF has only ${total} page${total === 1 ? '' : 's'}.` };
    if (b < a) return { parts: [], error: `"${t}": the first page must come before the last.` };
    const pages: number[] = [];
    for (let p = a; p <= b; p++) pages.push(p);
    parts.push(part(pages));
  }
  return { parts, error: null };
}

export function plan(mode: SplitMode, total: number, input: string): SplitPlan {
  if (total < 1) return { parts: [], error: 'This PDF has no pages.' };
  if (mode === 'ranges') return ranges(total, input);
  const n = Number(input.trim());
  if (!input.trim()) return { parts: [], error: null };
  return mode === 'every' ? everyN(total, n) : intoK(total, n);
}
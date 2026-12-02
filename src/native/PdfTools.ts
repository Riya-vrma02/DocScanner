import { NativeModules } from 'react-native';
import type { PdfWord } from '../lib/pdfSearch';

const { PdfTools } = NativeModules;

/** In-app PDF viewing: page images, page text with word positions, OCR for pages without text. */
export const PdfToolsNative = {
  /** Page sizes in points, rotation applied. Rejects PDF_PROTECTED for password-locked files. */
  getPageSizes: (path: string): Promise<{ w: number; h: number }[]> => PdfTools.getPageSizes(path),

  /** Renders a page `widthPx` wide to a JPEG at outPath (reused if present). Resolves outPath. */
  renderPage: (path: string, index: number, widthPx: number, outPath: string): Promise<string> =>
    PdfTools.renderPage(path, index, widthPx, outPath),

  /** Words of every page (empty for pages without a text layer); `error` set if the text couldn't be read. */
  extractText: async (path: string): Promise<{ pages: PdfWord[][]; error: string | null }> =>
    JSON.parse(await PdfTools.extractText(path)),

  /** OCR one page (for scans without text). Cached in cacheDir. */
  /** Splits without re-rendering: parts are lists of 0-based page numbers, one output path each. */
  splitPdf: (path: string, name: string, parts: number[][], outputs: string[]): Promise<{ path: string; pages: number; size: number }[]> =>
    PdfTools.splitPdf(path, name, parts, outputs),

  ocrPage: async (path: string, index: number, cacheDir: string): Promise<PdfWord[]> =>
    JSON.parse(await PdfTools.ocrPage(path, index, cacheDir)),
};
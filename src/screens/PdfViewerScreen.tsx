import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  View, Text, StyleSheet, FlatList, Image, TextInput, TouchableOpacity, ActivityIndicator,
  useWindowDimensions, PixelRatio, BackHandler, Alert, ViewToken,
} from 'react-native';
import Share from 'react-native-share';
import { PdfToolsNative } from '../native/PdfTools';
import { DocScannerNative } from '../native/DocScannerNative';
import ToolIcon from '../components/ToolIcon';
import { indexPage, searchPdf, Match, PageIndex, PdfWord } from '../lib/pdfSearch';

const GAP = 10;          // space between pages
const SIDE = 8;          // page margin left/right
const TOP_PAD = 10;

/** Small stable hash of the file path, for cache file names. */
function hash(s: string): string {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
  return h.toString(36);
}

interface PageProps {
  index: number;
  width: number;
  height: number;
  uri: string | undefined;
  /** Matches on this page, and which of them (global index) is the current one. */
  hits: { idx: number; m: Match }[];
  current: number;
}

/** One page: its image plus yellow boxes on every match, orange on the current one. */
const PageView = memo(function PageView({ index, width, height, uri, hits, current }: PageProps) {
  return (
    <View style={[styles.page, { width, height }]}>
      {uri ? (
        <Image source={{ uri }} style={{ width, height }} resizeMode="stretch" fadeDuration={0} />
      ) : (
        <View style={styles.pageLoading}><ActivityIndicator color="#9AA0A6" /></View>
      )}
      {hits.map(({ idx, m }) =>
        m.rects.map((r, k) => {
          const pad = Math.max(1.5, (r.y1 - r.y0) * height * 0.08);
          return (
            <View
              key={`${idx}_${k}`}
              pointerEvents="none"
              style={[
                styles.hit,
                idx === current && styles.hitCurrent,
                {
                  left: r.x0 * width - pad,
                  top: r.y0 * height - pad,
                  width: (r.x1 - r.x0) * width + 2 * pad,
                  height: (r.y1 - r.y0) * height + 2 * pad,
                },
              ]}
            />
          );
        })
      )}
      <View style={styles.pageNo} pointerEvents="none">
        <Text style={styles.pageNoText}>{index + 1}</Text>
      </View>
    </View>
  );
});

/**
 * In-app PDF viewer with search: as you type, every match on every page is highlighted;
 * "3 of 12" with ↑ ↓ jumps between them (like searching a WhatsApp chat).
 * Text comes from the PDF itself; pages without text (scans) are read with the app's OCR.
 */
export default function PdfViewerScreen({ route, navigation }: any) {
  const path: string = route.params.path;
  const name: string = route.params.name ?? path.split('/').pop();
  const { width: screenW } = useWindowDimensions();
  const pageW = screenW - 2 * SIDE;

  const [sizes, setSizes] = useState<{ w: number; h: number }[] | null>(null);
  const [uris, setUris] = useState<Record<number, string>>({});
  const [words, setWords] = useState<(PdfWord[] | null)[]>([]);   // null = not known yet
  const [textLoaded, setTextLoaded] = useState(false);
  const [ocr, setOcr] = useState<{ done: number; total: number } | null>(null);

  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [q, setQ] = useState('');          // debounced query
  const [current, setCurrent] = useState(0);

  const listRef = useRef<FlatList>(null);
  const requested = useRef(new Set<number>());
  const firstVisible = useRef(0);
  const ocrStarted = useRef(false);
  const cacheDir = useRef<string>('');

  // ---- open: page sizes, then the text of all pages (in the background)
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        cacheDir.current = `${await DocScannerNative.getCacheDirectory()}/pdfview`;
        const s = await PdfToolsNative.getPageSizes(path);
        if (!alive) return;
        setSizes(s);
        setWords(new Array(s.length).fill(null));
        const t = await PdfToolsNative.extractText(path);
        if (!alive) return;
        setWords(s.map((_, i) => t.pages[i] ?? []));
        setTextLoaded(true);
      } catch (e: any) {
        Alert.alert('Can\'t open PDF', e?.code === 'PDF_PROTECTED' ? 'This PDF is password-protected.' : (e?.message ?? String(e)));
        navigation.goBack();
      }
    })();
    return () => { alive = false; };
  }, [path, navigation]);

  // ---- layout of the pages (all heights are known, so the list can jump anywhere)
  const layout = useMemo(() => {
    const heights = (sizes ?? []).map((s) => Math.round(pageW * s.h / Math.max(1, s.w)));
    const offsets: number[] = [];
    let y = TOP_PAD;
    for (const h of heights) { offsets.push(y); y += h + GAP; }
    return { heights, offsets };
  }, [sizes, pageW]);

  // ---- page images, rendered when a page comes near the screen
  const pxWidth = Math.min(1800, Math.round(pageW * PixelRatio.get()));
  const requestRender = useCallback((i: number) => {
    if (requested.current.has(i) || !cacheDir.current) return;
    requested.current.add(i);
    const out = `${cacheDir.current}/${hash(path)}_${i}_${pxWidth}.jpg`;
    PdfToolsNative.renderPage(path, i, pxWidth, out)
      .then((p) => setUris((u) => ({ ...u, [i]: `file://${p}` })))
      .catch(() => requested.current.delete(i));
  }, [path, pxWidth]);

  const onViewable = useRef(({ viewableItems }: { viewableItems: ViewToken[] }) => {
    if (!viewableItems.length) return;
    const idx = viewableItems.map((v) => v.index ?? 0);
    firstVisible.current = Math.min(...idx);
    for (let i = Math.max(0, Math.min(...idx) - 1); i <= Math.max(...idx) + 1; i++) requestRenderRef.current(i);
  }).current;
  const requestRenderRef = useRef(requestRender);
  requestRenderRef.current = requestRender;
  useEffect(() => { if (sizes) for (let i = 0; i < Math.min(2, sizes.length); i++) requestRender(i); }, [sizes, requestRender]);

  // ---- OCR for pages that have no text (started when search opens)
  useEffect(() => {
    if (!searchOpen || !textLoaded || ocrStarted.current) return;
    const todo = words.map((w, i) => (w && w.length === 0 ? i : -1)).filter((i) => i >= 0);
    if (!todo.length) return;
    ocrStarted.current = true;
    let alive = true;
    (async () => {
      setOcr({ done: 0, total: todo.length });
      for (let k = 0; k < todo.length && alive; k++) {
        const i = todo[k];
        try {
          const w = await PdfToolsNative.ocrPage(path, i, cacheDir.current);
          if (!alive) return;
          setWords((cur) => { const n = [...cur]; n[i] = w; return n; });
        } catch {
          // unreadable page: leave it without text
        }
        setOcr({ done: k + 1, total: todo.length });
      }
      if (alive) setOcr(null);
    })();
    return () => { alive = false; ocrStarted.current = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchOpen, textLoaded]);

  // ---- search
  useEffect(() => {
    const t = setTimeout(() => setQ(query), 200);
    return () => clearTimeout(t);
  }, [query]);

  const index: (PageIndex | null)[] = useMemo(() => words.map((w) => (w ? indexPage(w) : null)), [words]);
  const matches = useMemo(() => (searchOpen ? searchPdf(index, q) : []), [index, q, searchOpen]);

  const byPage = useMemo(() => {
    const m: Record<number, { idx: number; m: Match }[]> = {};
    matches.forEach((x, idx) => { (m[x.page] = m[x.page] || []).push({ idx, m: x }); });
    return m;
  }, [matches]);

  const scrollTo = useCallback((m: Match | undefined) => {
    if (!m || !layout.offsets.length) return;
    const y = layout.offsets[m.page] + (m.rects[0]?.y0 ?? 0) * layout.heights[m.page];
    listRef.current?.scrollToOffset({ offset: Math.max(0, y - 160), animated: true });
  }, [layout]);

  // New query: go to the first match from the page you're looking at onwards.
  const lastQ = useRef('');
  useEffect(() => {
    if (!matches.length) return;
    if (q !== lastQ.current) {
      lastQ.current = q;
      let i = matches.findIndex((m) => m.page >= firstVisible.current);
      if (i < 0) i = 0;
      setCurrent(i);
      scrollTo(matches[i]);
    } else if (current >= matches.length) {
      setCurrent(matches.length - 1);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [matches]);

  function step(d: 1 | -1) {
    if (!matches.length) return;
    const i = (current + d + matches.length) % matches.length;
    setCurrent(i);
    scrollTo(matches[i]);
  }

  function closeSearch() {
    setSearchOpen(false);
    setQuery(''); setQ(''); lastQ.current = '';
  }

  // Back button closes the search first.
  useEffect(() => {
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      if (searchOpen) { closeSearch(); return true; }
      return false;
    });
    return () => sub.remove();
  }, [searchOpen]);

  // ---- header: title + search + share; while searching the search bar replaces it (like WhatsApp)
  useEffect(() => {
    navigation.setOptions({
      headerShown: !searchOpen,
      title: name,
      headerRight: () => (
        <View style={styles.headerBtns}>
          <TouchableOpacity onPress={() => setSearchOpen(true)} style={styles.headerBtn} hitSlop={8}>
            <ToolIcon name="search" size={24} />
          </TouchableOpacity>
          <TouchableOpacity
            onPress={() => Share.open({ url: `file://${path}`, type: 'application/pdf' }).catch(() => {})}
            style={styles.headerBtn}
            hitSlop={8}
          >
            <ToolIcon name="share" size={22} />
          </TouchableOpacity>
        </View>
      ),
    });
  }, [navigation, searchOpen, name, path]);

  const noTextAtAll = textLoaded && words.length > 0 && words.every((w) => !w || w.length === 0) && !ocr;

  let status = '';
  if (searchOpen) {
    if (!textLoaded) status = 'Reading the document…';
    else if (ocr) status = `Reading scanned pages with OCR… ${ocr.done} of ${ocr.total}`;
    else if (q.trim() && !matches.length) status = noTextAtAll ? 'No readable text found in this PDF' : 'No results';
  }

  return (
    <View style={styles.container}>
      {searchOpen && (
        <View style={styles.searchBar}>
          <TouchableOpacity onPress={closeSearch} style={styles.barBtn} hitSlop={8}>
            <ToolIcon name="back" size={24} />
          </TouchableOpacity>
          <TextInput
            value={query}
            onChangeText={setQuery}
            placeholder="Search in PDF…"
            placeholderTextColor="#9AA0A6"
            style={styles.input}
            autoFocus
            returnKeyType="search"
            blurOnSubmit={false}
            onSubmitEditing={() => step(1)}
            autoCorrect={false}
            autoCapitalize="none"
          />
          {matches.length > 0 && (
            <Text style={styles.count}>{current + 1} of {matches.length}{matches.length >= 2000 ? '+' : ''}</Text>
          )}
          <TouchableOpacity onPress={() => step(-1)} disabled={!matches.length} style={[styles.barBtn, !matches.length && styles.dim]} hitSlop={6}>
            <ToolIcon name="up" size={22} />
          </TouchableOpacity>
          <TouchableOpacity onPress={() => step(1)} disabled={!matches.length} style={[styles.barBtn, !matches.length && styles.dim]} hitSlop={6}>
            <ToolIcon name="down" size={22} />
          </TouchableOpacity>
        </View>
      )}
      {status ? (
        <View style={styles.status}>
          {(ocr || !textLoaded) && <ActivityIndicator size="small" color="#FFFFFF" style={{ marginRight: 8 }} />}
          <Text style={styles.statusText}>{status}</Text>
        </View>
      ) : null}

      {!sizes ? (
        <View style={styles.center}><ActivityIndicator size="large" color="#FFFFFF" /></View>
      ) : (
        <FlatList
          ref={listRef}
          data={sizes}
          keyExtractor={(_, i) => String(i)}
          contentContainerStyle={{ paddingTop: TOP_PAD, paddingBottom: 40, alignItems: 'center' }}
          getItemLayout={(_, i) => ({ length: layout.heights[i] + GAP, offset: layout.offsets[i], index: i })}
          onViewableItemsChanged={onViewable}
          viewabilityConfig={{ itemVisiblePercentThreshold: 1 }}
          windowSize={5}
          initialNumToRender={2}
          maxToRenderPerBatch={3}
          removeClippedSubviews
          keyboardShouldPersistTaps="handled"
          renderItem={({ index: i }) => (
            <View style={{ height: layout.heights[i] + GAP }}>
              <PageView
                index={i}
                width={pageW}
                height={layout.heights[i]}
                uri={uris[i]}
                hits={byPage[i] ?? EMPTY}
                current={current}
              />
            </View>
          )}
          extraData={[uris, byPage, current]}
        />
      )}
    </View>
  );
}

const EMPTY: { idx: number; m: Match }[] = [];

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#3A3C40' },
  center: { flex: 1, alignItems: 'center', justifyContent: 'center' },
  page: { backgroundColor: '#FFFFFF', borderRadius: 2, overflow: 'hidden' },
  pageLoading: { ...StyleSheet.absoluteFillObject, alignItems: 'center', justifyContent: 'center' },
  pageNo: {
    position: 'absolute', right: 8, bottom: 8, minWidth: 26, height: 24, borderRadius: 5, paddingHorizontal: 6,
    backgroundColor: 'rgba(110,112,116,0.85)', alignItems: 'center', justifyContent: 'center',
  },
  pageNoText: { color: '#FFFFFF', fontSize: 13, fontWeight: '600' },
  hit: { position: 'absolute', backgroundColor: 'rgba(255, 214, 10, 0.42)', borderRadius: 2 },
  hitCurrent: { backgroundColor: 'rgba(255, 140, 0, 0.55)', borderWidth: 1.5, borderColor: '#E8710A' },

  headerBtns: { flexDirection: 'row', alignItems: 'center', gap: 18 },
  headerBtn: { padding: 2 },

  searchBar: {
    flexDirection: 'row', alignItems: 'center', backgroundColor: '#1F2125',
    paddingHorizontal: 8, paddingVertical: 8, gap: 4,
  },
  barBtn: { padding: 8 },
  dim: { opacity: 0.35 },
  input: { flex: 1, color: '#FFFFFF', fontSize: 17, paddingVertical: 6, paddingHorizontal: 6 },
  count: { color: '#BDC1C6', fontSize: 14, marginHorizontal: 4 },
  status: {
    flexDirection: 'row', alignItems: 'center', backgroundColor: '#2A2C30',
    paddingHorizontal: 16, paddingVertical: 8,
  },
  statusText: { color: '#E8EAED', fontSize: 13 },
});
import React, { useEffect, useMemo, useState } from 'react';
import {
  View, Text, StyleSheet, TouchableOpacity, TextInput, ScrollView, Image, Alert, Modal, ActivityIndicator,
} from 'react-native';
import { DocScannerNative } from '../native/DocScannerNative';
import { PdfToolsNative } from '../native/PdfTools';
import ToolIcon from '../components/ToolIcon';
import { filesDir, formatSize } from '../lib/files';
import { plan, SplitMode } from '../lib/splitPlan';

interface Source { path: string; name: string; pages: number; thumb: string | null }

const MODES: { mode: SplitMode; label: string; hint: string; placeholder: string }[] = [
  { mode: 'ranges', label: 'Page numbers', hint: 'One file per range, separated by commas.', placeholder: 'e.g. 1-3, 4, 5-10' },
  { mode: 'every', label: 'Every N pages', hint: 'How many pages in each file?', placeholder: 'e.g. 2' },
  { mode: 'parts', label: 'Into N files', hint: 'How many files? Pages are shared out evenly.', placeholder: 'e.g. 3' },
];

/**
 * Split a PDF into several PDFs: every N pages, into N files, or by typed page ranges.
 * Pages are copied as they are (not re-rendered). The files are saved in Files.
 * Opened from Home (pick a PDF) or from Files (route param `path`).
 */
export default function SplitScreen({ route, navigation }: any) {
  const [src, setSrc] = useState<Source | null>(null);
  const [mode, setMode] = useState<SplitMode>('ranges');
  const [input, setInput] = useState('');
  const [baseName, setBaseName] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [done, setDone] = useState<{ path: string; name: string; pages: number; size: number }[] | null>(null);

  // Opened from Files with a file already chosen
  useEffect(() => {
    const p = route?.params?.path as string | undefined;
    if (!p) return;
    const name = (route.params.name as string) ?? p.split('/').pop() ?? 'document.pdf';
    PdfToolsNative.getPageSizes(p)
      .then((s) => pickSource({ path: p, name, pages: s.length, thumb: null }))
      .catch((e: any) => Alert.alert('Can\'t open PDF', e?.code === 'PDF_PROTECTED' ? 'This PDF is password-protected.' : (e?.message ?? String(e))));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route?.params?.path]);

  function pickSource(s: Source) {
    setSrc(s);
    setBaseName(s.name.replace(/\.pdf$/i, ''));
    setInput('');
    setDone(null);
  }

  async function choosePdf() {
    try {
      const docDir = await DocScannerNative.getDocumentDirectory();
      const dir = `${docDir}/split_inputs`;
      await DocScannerNative.mkdir(dir);
      setBusy('Opening PDF…');
      const picked = await DocScannerNative.pickPdfsForMerge(dir);
      const first = picked[0];
      if (!first) return;
      if (first.protected) { Alert.alert('Password-protected', `${first.name} can't be split.`); return; }
      pickSource({ path: first.path, name: first.name, pages: first.pages, thumb: first.thumb });
    } catch (e: any) {
      if (e?.code !== 'PDF_CANCELLED') Alert.alert('Couldn\'t open PDF', e?.message ?? String(e));
    } finally {
      setBusy(null);
    }
  }

  const result = useMemo(() => (src ? plan(mode, src.pages, input) : { parts: [], error: null }), [src, mode, input]);

  async function doSplit() {
    if (!src || !result.parts.length) return;
    const base = (baseName.trim() || src.name.replace(/\.pdf$/i, '')).replace(/[\\/:*?"<>|]/g, '_');
    setBusy(`Making ${result.parts.length} files…`);
    try {
      const dir = await filesDir();
      const names = result.parts.map((p) => `${base}_pages_${p.label.replace(/, /g, '+')}.pdf`);
      const res = await PdfToolsNative.splitPdf(
        src.path, src.name,
        result.parts.map((p) => p.pages.map((n) => n - 1)),
        names.map((n) => `${dir}/${n}`),
      );
      setDone(res.map((r, i) => ({ ...r, name: names[i] })));
    } catch (e: any) {
      Alert.alert('Split failed', e?.message ?? String(e));
    } finally {
      setBusy(null);
    }
  }

  const m = MODES.find((x) => x.mode === mode)!;

  return (
    <View style={styles.container}>
      {!src ? (
        <View style={styles.empty}>
          <ToolIcon name="split" size={56} color="#BDC1C6" />
          <Text style={styles.emptyTitle}>Split a PDF</Text>
          <Text style={styles.emptyText}>Make several PDFs from one: every few pages, a number of equal parts, or the page ranges you type.</Text>
          <TouchableOpacity style={styles.primaryWide} onPress={choosePdf}>
            <Text style={styles.primaryText}>Choose PDF</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <>
          <ScrollView contentContainerStyle={{ padding: 16, paddingBottom: 30 }} keyboardShouldPersistTaps="handled">
            <View style={styles.fileRow}>
              {src.thumb
                ? <Image source={{ uri: `file://${src.thumb}` }} style={styles.thumb} resizeMode="contain" />
                : <View style={[styles.thumb, styles.thumbBlank]}><ToolIcon name="pdf" size={26} color="#5F6368" /></View>}
              <View style={{ flex: 1 }}>
                <Text style={styles.fileName} numberOfLines={2}>{src.name}</Text>
                <Text style={styles.meta}>{src.pages} page{src.pages === 1 ? '' : 's'}</Text>
              </View>
              <TouchableOpacity onPress={choosePdf} style={styles.changeBtn}>
                <Text style={styles.changeText}>Change</Text>
              </TouchableOpacity>
            </View>

            <Text style={styles.label}>Split by</Text>
            <View style={styles.modes}>
              {MODES.map((x) => (
                <TouchableOpacity
                  key={x.mode}
                  style={[styles.mode, mode === x.mode && styles.modeOn]}
                  onPress={() => { setMode(x.mode); setInput(''); }}
                >
                  <Text style={[styles.modeText, mode === x.mode && styles.modeTextOn]}>{x.label}</Text>
                </TouchableOpacity>
              ))}
            </View>

            <Text style={styles.label}>{m.hint}</Text>
            <TextInput
              value={input}
              onChangeText={setInput}
              placeholder={m.placeholder}
              placeholderTextColor="#80868B"
              keyboardType={mode === 'ranges' ? 'numbers-and-punctuation' : 'number-pad'}
              style={styles.input}
            />
            {result.error ? <Text style={styles.error}>{result.error}</Text> : null}

            {result.parts.length > 0 && (
              <>
                <Text style={styles.label}>You'll get {result.parts.length} files</Text>
                <View style={styles.preview}>
                  {result.parts.slice(0, 50).map((p, i) => (
                    <View key={i} style={styles.partRow}>
                      <Text style={styles.partNo}>{i + 1}</Text>
                      <Text style={styles.partText}>Pages {p.label}</Text>
                      <Text style={styles.partCount}>{p.pages.length} page{p.pages.length === 1 ? '' : 's'}</Text>
                    </View>
                  ))}
                  {result.parts.length > 50 && <Text style={styles.meta}>…and {result.parts.length - 50} more</Text>}
                </View>
              </>
            )}

            <Text style={styles.label}>File names start with</Text>
            <TextInput value={baseName} onChangeText={setBaseName} style={styles.input} placeholderTextColor="#80868B" />
          </ScrollView>

          <View style={styles.bottomBar}>
            <TouchableOpacity
              style={[styles.primaryBtn, !result.parts.length && styles.dim]}
              disabled={!result.parts.length}
              onPress={doSplit}
            >
              <Text style={styles.primaryText}>
                {result.parts.length ? `Split into ${result.parts.length} files` : 'Split'}
              </Text>
            </TouchableOpacity>
          </View>
        </>
      )}

      <Modal transparent visible={busy !== null} animationType="fade">
        <View style={styles.overlay}>
          <View style={styles.busyCard}>
            <ActivityIndicator size="large" color={BLUE} />
            <Text style={styles.busyText}>{busy}</Text>
          </View>
        </View>
      </Modal>

      <Modal transparent visible={done !== null} animationType="slide" onRequestClose={() => setDone(null)}>
        <View style={styles.sheetOverlay}>
          <View style={styles.sheet}>
            <Text style={styles.sheetTitle}>{done?.length} PDFs ready</Text>
            <Text style={styles.sheetSub}>Saved in Files. Tap one to open it.</Text>
            <ScrollView style={{ maxHeight: 320 }}>
              {done?.map((f) => (
                <TouchableOpacity
                  key={f.path}
                  style={styles.doneRow}
                  onPress={() => { setDone(null); navigation.navigate('PdfViewer', { path: f.path, name: f.name }); }}
                >
                  <Text style={styles.doneName} numberOfLines={1}>{f.name}</Text>
                  <Text style={styles.doneMeta}>{f.pages} page{f.pages === 1 ? '' : 's'} · {formatSize(f.size)}</Text>
                </TouchableOpacity>
              ))}
            </ScrollView>
            <TouchableOpacity style={styles.sheetOption} onPress={() => { setDone(null); navigation.navigate('Files'); }}>
              <Text style={styles.sheetText}>Show in Files</Text>
            </TouchableOpacity>
            <TouchableOpacity onPress={() => setDone(null)}>
              <Text style={styles.doneText}>Done</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const BLUE = '#1A73E8';

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#3A3C40' },
  empty: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24 },
  emptyTitle: { color: '#FFFFFF', fontSize: 20, fontWeight: '700', marginTop: 14 },
  emptyText: { color: '#BDC1C6', fontSize: 15, marginTop: 8, textAlign: 'center' },
  primaryWide: { alignSelf: 'stretch', height: 52, borderRadius: 26, backgroundColor: BLUE, alignItems: 'center', justifyContent: 'center', marginTop: 24 },
  fileRow: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#1F2125', borderRadius: 10, padding: 10, gap: 12 },
  thumb: { width: 46, height: 62, backgroundColor: '#FFFFFF', borderRadius: 3 },
  thumbBlank: { alignItems: 'center', justifyContent: 'center', backgroundColor: '#E8EAED' },
  fileName: { color: '#FFFFFF', fontSize: 15, fontWeight: '600' },
  meta: { color: '#BDC1C6', fontSize: 13, marginTop: 3 },
  changeBtn: { paddingHorizontal: 12, paddingVertical: 6, borderRadius: 16, borderWidth: 1, borderColor: '#FFFFFF66' },
  changeText: { color: '#FFFFFF', fontSize: 13, fontWeight: '600' },
  label: { color: '#BDC1C6', fontSize: 13, marginTop: 18, marginBottom: 8 },
  modes: { flexDirection: 'row', gap: 8 },
  mode: { flex: 1, paddingVertical: 10, borderRadius: 10, borderWidth: 1, borderColor: '#5F6368', alignItems: 'center', backgroundColor: '#1F2125' },
  modeOn: { borderColor: BLUE, backgroundColor: '#1A73E833' },
  modeText: { color: '#E8EAED', fontSize: 13, fontWeight: '600', textAlign: 'center' },
  modeTextOn: { color: '#FFFFFF' },
  input: { backgroundColor: '#1F2125', color: '#FFFFFF', borderRadius: 8, paddingHorizontal: 12, height: 48, fontSize: 16 },
  error: { color: '#F28B82', fontSize: 13, marginTop: 8 },
  preview: { backgroundColor: '#1F2125', borderRadius: 10, paddingVertical: 4 },
  partRow: { flexDirection: 'row', alignItems: 'center', paddingVertical: 9, paddingHorizontal: 12, borderBottomWidth: 1, borderBottomColor: '#2E3034' },
  partNo: { color: '#BDC1C6', width: 26, fontWeight: '700' },
  partText: { color: '#FFFFFF', flex: 1, fontSize: 15 },
  partCount: { color: '#BDC1C6', fontSize: 13 },
  bottomBar: { padding: 16, backgroundColor: '#1F2125' },
  primaryBtn: { height: 52, borderRadius: 26, backgroundColor: BLUE, alignItems: 'center', justifyContent: 'center' },
  primaryText: { color: '#FFFFFF', fontSize: 16, fontWeight: '700' },
  dim: { opacity: 0.35 },
  overlay: { flex: 1, backgroundColor: '#00000088', alignItems: 'center', justifyContent: 'center' },
  busyCard: { backgroundColor: '#FFFFFF', borderRadius: 12, padding: 24, alignItems: 'center', minWidth: 200 },
  busyText: { marginTop: 12, fontSize: 16, color: '#111' },
  sheetOverlay: { flex: 1, backgroundColor: '#00000066', justifyContent: 'flex-end' },
  sheet: { backgroundColor: '#FFFFFF', padding: 20, borderTopLeftRadius: 16, borderTopRightRadius: 16 },
  sheetTitle: { fontSize: 18, fontWeight: '600', color: '#111' },
  sheetSub: { fontSize: 13, color: '#666', marginTop: 4, marginBottom: 8 },
  doneRow: { paddingVertical: 12, borderBottomWidth: 1, borderBottomColor: '#EEE' },
  doneName: { fontSize: 15, color: BLUE, fontWeight: '600' },
  doneMeta: { fontSize: 12, color: '#666', marginTop: 2 },
  sheetOption: { paddingVertical: 16, borderBottomWidth: 1, borderBottomColor: '#EEE' },
  sheetText: { fontSize: 16, color: BLUE, fontWeight: '600' },
  doneText: { textAlign: 'center', color: '#111', marginTop: 14, fontSize: 16, fontWeight: '600' },
});
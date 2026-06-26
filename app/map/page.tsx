'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import DeckGL from '@deck.gl/react';
import { LineLayer, ScatterplotLayer } from '@deck.gl/layers';
import { OrthographicView } from '@deck.gl/core';
import { AnimatePresence, motion } from 'framer-motion';

interface Point {
  id: number;
  name: string;
  x: number;
  y: number;
  tags: string[];
  one_liner?: string;
  long_description?: string;
  status?: string;
  batch?: string;
  stage?: string;
  logo_url?: string;
  cluster_id?: number;
}

interface ScoredPoint extends Point {
  score: number;
  reasons: string[];
}

interface SignalStat {
  tag: string;
  matched: number;
  total: number;
  successful: number;
  inactive: number;
  successRate: number;
  inactiveRate: number;
}

interface TagStat {
  tag: string;
  count: number;
}

interface ThesisAnalysis {
  tokens: string[];
  scored: ScoredPoint[];
  matches: ScoredPoint[];
  topComps: ScoredPoint[];
  topTags: TagStat[];
  crowdedZones: SignalStat[];
  whiteSpaces: SignalStat[];
  riskZones: SignalStat[];
  outcome: {
    active: number;
    acquired: number;
    public: number;
    inactive: number;
  };
}

type ViewMode = 'thesis' | 'outcome';
type InsightTab = 'brief' | 'comps' | 'signals' | 'questions';

const THESIS_EXAMPLES = [
  'Vertical AI for regulated healthcare admin workflows',
  'Developer infrastructure for AI agents and automated QA',
  'Climate hard tech for industrial supply chains',
];

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://127.0.0.1:8003';

const STOP_WORDS = new Set([
  'a',
  'an',
  'and',
  'are',
  'as',
  'at',
  'be',
  'by',
  'for',
  'from',
  'in',
  'into',
  'is',
  'it',
  'of',
  'on',
  'or',
  'our',
  'that',
  'the',
  'their',
  'to',
  'with',
  'we',
  'who',
]);

const STATUS_COLORS: Record<string, [number, number, number, number]> = {
  active: [214, 80, 60, 170],
  acquired: [185, 28, 28, 220],
  public: [79, 22, 22, 235],
  inactive: [196, 181, 173, 110],
  unknown: [220, 205, 198, 85],
};

const DEFAULT_VIEW_STATE = {
  target: [0, 0, 0] as [number, number, number],
  zoom: 1.4,
  minZoom: 0,
  maxZoom: 12,
};

const NAV_ITEMS = [
  { key: 'solutions', label: 'Solutions' },
  { key: 'market', label: 'Market map' },
  { key: 'comps', label: 'Comps' },
  { key: 'diligence', label: 'Diligence' },
] as const;

type NavAction = typeof NAV_ITEMS[number]['key'];

const BUTTON_MOTION = {
  whileHover: { y: -1 },
  whileTap: { scale: 0.98 },
  transition: { type: 'spring', stiffness: 520, damping: 32 },
} as const;

const PANEL_MOTION = {
  initial: { opacity: 0, y: 8 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -8 },
  transition: { duration: 0.18 },
} as const;

function normalizeText(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9+#\s-]/g, ' ');
}

function tokenize(value: string) {
  return Array.from(new Set(
    normalizeText(value)
      .split(/\s+/)
      .map((token) => token.trim())
      .filter((token) => token.length > 2 && !STOP_WORDS.has(token))
  ));
}

function pointText(point: Point) {
  return normalizeText([
    point.name,
    point.one_liner,
    point.long_description,
    ...(point.tags || []),
  ].join(' '));
}

function getStatusKey(point: Point) {
  return (point.status || 'unknown').toLowerCase();
}

function isSuccessfulOutcome(point: Point) {
  const status = getStatusKey(point);
  return status === 'acquired' || status === 'public';
}

function scorePointForThesis(point: Point, thesis: string, tokens: string[]): ScoredPoint {
  const text = pointText(point);
  const thesisText = normalizeText(thesis);
  const reasons: string[] = [];
  let score = 0;

  for (const tag of point.tags || []) {
    const normalizedTag = normalizeText(tag).trim();
    if (!normalizedTag) continue;

    if (thesisText.includes(normalizedTag)) {
      score += 7;
      reasons.push(`tag: ${tag}`);
      continue;
    }

    const tagTokens = tokenize(normalizedTag);
    const overlap = tagTokens.filter((token) => tokens.includes(token));
    if (overlap.length > 0) {
      score += overlap.length * 3;
      reasons.push(`related tag: ${tag}`);
    }
  }

  const matchedTokens = tokens.filter((token) => text.includes(token));
  if (matchedTokens.length > 0) {
    score += matchedTokens.length;
    reasons.push(`terms: ${matchedTokens.slice(0, 5).join(', ')}`);
  }

  if (point.stage === 'Growth') score += 1;
  if (isSuccessfulOutcome(point)) score += 1.5;

  return {
    ...point,
    score,
    reasons: Array.from(new Set(reasons)).slice(0, 3),
  };
}

function computeTagSignals(points: Point[], matches: ScoredPoint[]): {
  topTags: TagStat[];
  crowdedZones: SignalStat[];
  whiteSpaces: SignalStat[];
  riskZones: SignalStat[];
} {
  const totalByTag = new Map<string, { total: number; successful: number; inactive: number }>();
  const matchedByTag = new Map<string, number>();

  for (const point of points) {
    for (const tag of point.tags || []) {
      const stat = totalByTag.get(tag) || { total: 0, successful: 0, inactive: 0 };
      stat.total += 1;
      if (isSuccessfulOutcome(point)) stat.successful += 1;
      if (getStatusKey(point) === 'inactive') stat.inactive += 1;
      totalByTag.set(tag, stat);
    }
  }

  for (const point of matches) {
    for (const tag of point.tags || []) {
      matchedByTag.set(tag, (matchedByTag.get(tag) || 0) + 1);
    }
  }

  const topTags = Array.from(matchedByTag.entries())
    .map(([tag, count]) => ({ tag, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);

  const signals = Array.from(matchedByTag.entries()).map(([tag, matched]) => {
    const totals = totalByTag.get(tag) || { total: matched, successful: 0, inactive: 0 };
    return {
      tag,
      matched,
      total: totals.total,
      successful: totals.successful,
      inactive: totals.inactive,
      successRate: totals.total ? totals.successful / totals.total : 0,
      inactiveRate: totals.total ? totals.inactive / totals.total : 0,
    };
  });

  const crowdedZones = signals
    .filter((signal) => signal.total >= 80 || signal.matched >= 12)
    .sort((a, b) => b.matched * Math.log(b.total + 1) - a.matched * Math.log(a.total + 1))
    .slice(0, 5);

  const whiteSpaces = signals
    .filter((signal) => signal.total <= 90 && signal.matched >= 2)
    .sort((a, b) => (b.successRate + b.matched / 20) - (a.successRate + a.matched / 20))
    .slice(0, 5);

  const riskZones = signals
    .filter((signal) => signal.total >= 10 && signal.inactiveRate >= 0.2)
    .sort((a, b) => b.inactiveRate - a.inactiveRate)
    .slice(0, 5);

  return { topTags, crowdedZones, whiteSpaces, riskZones };
}

function buildAnalysis(points: Point[], thesis: string, minScore: number): ThesisAnalysis {
  const tokens = tokenize(thesis);
  const scored = points
    .map((point) => scorePointForThesis(point, thesis, tokens))
    .filter((point) => point.score > 0)
    .sort((a, b) => b.score - a.score);

  const matches = scored.filter((point) => point.score >= minScore).slice(0, 160);
  const topComps = scored.slice(0, 10);
  const tagSignals = computeTagSignals(points, matches);

  const outcome = matches.reduce(
    (acc, point) => {
      const status = getStatusKey(point);
      if (status === 'active') acc.active += 1;
      if (status === 'acquired') acc.acquired += 1;
      if (status === 'public') acc.public += 1;
      if (status === 'inactive') acc.inactive += 1;
      return acc;
    },
    { active: 0, acquired: 0, public: 0, inactive: 0 }
  );

  return {
    tokens,
    scored,
    matches,
    topComps,
    ...tagSignals,
    outcome,
  };
}

function densityLabel(count: number) {
  if (count >= 120) return 'Crowded category';
  if (count >= 45) return 'Active but navigable';
  if (count >= 12) return 'Emerging pocket';
  return 'Sparse signal';
}

function fitScoreLabel(score: number) {
  if (score >= 18) return 'High';
  if (score >= 10) return 'Medium';
  return 'Light';
}

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

export default function MapPage() {
  const [points, setPoints] = useState<Point[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [thesisDraft, setThesisDraft] = useState(THESIS_EXAMPLES[0]);
  const [activeThesis, setActiveThesis] = useState(THESIS_EXAMPLES[0]);
  const [minScore, setMinScore] = useState(5);
  const [zoom, setZoom] = useState(1);
  const [viewMode, setViewMode] = useState<ViewMode>('thesis');
  const [showConnections, setShowConnections] = useState(true);
  const [search, setSearch] = useState('');
  const [selectedTag, setSelectedTag] = useState<string | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<ScoredPoint | Point | null>(null);
  const [viewState, setViewState] = useState<any>(DEFAULT_VIEW_STATE);
  const [insightTab, setInsightTab] = useState<InsightTab>('brief');
  const [activeNav, setActiveNav] = useState<NavAction>('market');
  const [hasAutoFocused, setHasAutoFocused] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [memoPreview, setMemoPreview] = useState('');
  const [isMemoOpen, setIsMemoOpen] = useState(false);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const memoTextRef = useRef<HTMLTextAreaElement | null>(null);

  const notify = useCallback((message: string) => {
    if (toastTimerRef.current) {
      clearTimeout(toastTimerRef.current);
    }

    setToast(message);
    toastTimerRef.current = setTimeout(() => setToast(null), 2200);
  }, []);

  const fetchPoints = useCallback(async () => {
    try {
      setLoading(true);
      const response = await fetch(`${API_BASE_URL}/points`);
      if (!response.ok) throw new Error('Failed to fetch YC company data');

      const rawData: Point[] = await response.json();
      const data = rawData.map((point) => ({
        ...point,
        tags: point.tags || [],
        x: point.x * 2,
        y: point.y * 2,
      }));

      setPoints(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchPoints();
  }, [fetchPoints]);

  useEffect(() => () => {
    if (toastTimerRef.current) {
      clearTimeout(toastTimerRef.current);
    }
  }, []);

  const analysis = useMemo(
    () => buildAnalysis(points, activeThesis, minScore),
    [points, activeThesis, minScore]
  );

  const matchedIds = useMemo(
    () => new Set(analysis.matches.map((point) => point.id)),
    [analysis.matches]
  );

  const scoreById = useMemo(() => {
    const map = new Map<number, ScoredPoint>();
    for (const point of analysis.scored) {
      map.set(point.id, point);
    }
    return map;
  }, [analysis.scored]);

  const visiblePoints = useMemo(() => {
    let filtered = points;

    if (search.trim()) {
      const query = normalizeText(search);
      filtered = filtered.filter((point) => pointText(point).includes(query));
    }

    if (selectedTag) {
      filtered = filtered.filter((point) => point.tags?.includes(selectedTag));
    }

    return filtered;
  }, [points, search, selectedTag]);

  const visibleTopTags = useMemo(() => {
    const counts = new Map<string, number>();
    for (const point of points) {
      for (const tag of point.tags || []) {
        counts.set(tag, (counts.get(tag) || 0) + 1);
      }
    }

    return Array.from(counts.entries())
      .map(([tag, count]) => ({ tag, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 18);
  }, [points]);

  const matchCenter = useMemo(() => {
    const matches = analysis.matches.slice(0, 40);
    if (!matches.length) return null;

    return {
      x: matches.reduce((sum, point) => sum + point.x, 0) / matches.length,
      y: matches.reduce((sum, point) => sum + point.y, 0) / matches.length,
    };
  }, [analysis.matches]);

  const connectionData = useMemo(() => {
    if (!showConnections || !matchCenter) return [];

    return analysis.topComps.slice(0, 12).map((point) => ({
      source: matchCenter,
      target: point,
    }));
  }, [analysis.topComps, matchCenter, showConnections]);

  const diligenceQuestions = useMemo(() => {
    const primaryTag = analysis.topTags[0]?.tag || 'this market';
    const secondTag = analysis.topTags[1]?.tag || 'the wedge';
    const crowdedTag = analysis.crowdedZones[0]?.tag || primaryTag;
    const riskTag = analysis.riskZones[0]?.tag || primaryTag;

    return [
      `What budget owner has urgent pull for ${primaryTag}, and what existing line item does this replace?`,
      `Which workflow is the narrow initial wedge before expanding into ${secondTag}?`,
      `Why will this company win distribution if ${crowdedTag} already has visible startup density?`,
      `What failure mode explains the ${riskTag} inactive rate, and what is structurally different now?`,
      'Which proof point would make this investable within 30 days: usage depth, paid pilots, revenue, or founder-market evidence?',
    ];
  }, [analysis.crowdedZones, analysis.riskZones, analysis.topTags]);

  const exitSignal = analysis.outcome.acquired + analysis.outcome.public;
  const selectedScoredPoint = selectedPoint && 'score' in selectedPoint ? selectedPoint : null;

  useEffect(() => {
    if (!matchCenter || hasAutoFocused) return;

    setViewState({
      target: [matchCenter.x, matchCenter.y, 0] as [number, number, number],
      zoom: 3.8,
      minZoom: 0,
      maxZoom: 12,
    });
    setHasAutoFocused(true);
  }, [hasAutoFocused, matchCenter]);

  const focusThesis = useCallback(() => {
    if (!matchCenter) {
      notify('No matched companies to focus yet');
      return;
    }

    setViewState({
      target: [matchCenter.x, matchCenter.y, 0] as [number, number, number],
      zoom: 3.8,
      minZoom: 0,
      maxZoom: 12,
    });
    notify('Focused on the highest-fit cluster');
  }, [matchCenter, notify]);

  const runThesis = useCallback(() => {
    const nextThesis = thesisDraft.trim() || THESIS_EXAMPLES[0];
    setActiveThesis(nextThesis);
    setSelectedPoint(null);
    setSelectedTag(null);
    setSearch('');
    setViewMode('thesis');
    setInsightTab('brief');
    setActiveNav('market');
    setHasAutoFocused(false);
    notify('Thesis remapped');
  }, [notify, thesisDraft]);

  const applyExample = useCallback((example: string) => {
    setThesisDraft(example);
    setActiveThesis(example);
    setSelectedPoint(null);
    setSelectedTag(null);
    setSearch('');
    setViewMode('thesis');
    setInsightTab('brief');
    setActiveNav('market');
    setHasAutoFocused(false);
    notify('Example thesis mapped');
  }, [notify]);

  const buildMemoText = useCallback(() => {
    const toRows = (rows: string[]) => rows.length ? rows.join('\n') : '- No strong signal above the current threshold.';
    const topComps = analysis.topComps.slice(0, 6).map((point, index) => (
      `${index + 1}. ${point.name} (${fitScoreLabel(point.score)}, ${point.score.toFixed(1)}) - ${point.one_liner || 'No one-liner available'}`
    ));
    const crowded = analysis.crowdedZones.slice(0, 5).map((signal) => (
      `- ${signal.tag}: ${signal.matched} thesis matches, ${signal.total} total, ${percent(signal.successRate)} acquired/public`
    ));
    const whitespace = analysis.whiteSpaces.slice(0, 5).map((signal) => (
      `- ${signal.tag}: ${signal.matched} matches, ${signal.total} total, ${percent(signal.successRate)} acquired/public`
    ));
    const risks = analysis.riskZones.slice(0, 5).map((signal) => (
      `- ${signal.tag}: ${percent(signal.inactiveRate)} inactive across ${signal.total} companies`
    ));

    return [
      '# Venture Thesis Memo',
      '',
      `Thesis: ${activeThesis}`,
      '',
      '## Snapshot',
      `- Matched companies: ${analysis.matches.length}`,
      `- Active companies: ${analysis.outcome.active}`,
      `- Acquired or public: ${exitSignal}`,
      `- Density read: ${densityLabel(analysis.matches.length)}`,
      selectedScoredPoint ? `- Selected company: ${selectedScoredPoint.name}` : null,
      '',
      '## Top Comps',
      toRows(topComps),
      '',
      '## Crowded Zones',
      toRows(crowded),
      '',
      '## White-Space Hints',
      toRows(whitespace),
      '',
      '## Failure Watchlist',
      toRows(risks),
      '',
      '## Diligence Questions',
      ...diligenceQuestions.map((question, index) => `${index + 1}. ${question}`),
      '',
    ].filter((line): line is string => line !== null).join('\n');
  }, [activeThesis, analysis, diligenceQuestions, exitSignal, selectedScoredPoint]);

  const downloadMemo = useCallback((memo: string) => {
    const blob = new Blob([memo], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `venture-thesis-memo-${Date.now()}.md`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }, []);

  const exportMemo = useCallback(() => {
    const memo = buildMemoText();
    setMemoPreview(memo);
    setIsMemoOpen(true);
    notify('Memo preview opened');
  }, [buildMemoText, notify]);

  const copyMemo = useCallback(async () => {
    const memoField = memoTextRef.current;

    if (memoField) {
      memoField.focus();
      memoField.select();
    }

    try {
      const copied = document.execCommand('copy');
      if (!copied && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(memoPreview);
      }
      notify('Memo copied to clipboard');
    } catch {
      notify('Memo selected for copying');
    }
  }, [memoPreview, notify]);

  const handleNavAction = useCallback((action: NavAction) => {
    setActiveNav(action);

    if (action === 'solutions') {
      setInsightTab('brief');
      setViewMode('thesis');
      notify('Brief view opened');
      return;
    }

    if (action === 'market') {
      setViewMode('thesis');
      focusThesis();
      return;
    }

    if (action === 'comps') {
      setInsightTab('comps');
      notify('Top comps opened');
      return;
    }

    setInsightTab('questions');
    notify('Diligence questions opened');
  }, [focusThesis, notify]);

  const getPointColor = (point: Point): [number, number, number, number] => {
    const scored = scoreById.get(point.id);
    const isMatch = matchedIds.has(point.id);
    const isSelected = selectedPoint?.id === point.id;

    if (isSelected) return [18, 10, 9, 255];

    if (viewMode === 'outcome') {
      return STATUS_COLORS[getStatusKey(point)] || STATUS_COLORS.unknown;
    }

    if (isMatch && scored) {
      if (scored.score >= 18) return [205, 34, 31, 255];
      if (scored.score >= 10) return [238, 92, 72, 235];
      return [255, 151, 128, 210];
    }

    return [126, 103, 96, 46];
  };

  const layers = useMemo(() => {
    const mapLayers: any[] = [];

    if (connectionData.length) {
      mapLayers.push(new LineLayer({
        id: 'thesis-connections',
        data: connectionData,
        getSourcePosition: (d: any) => [d.source.x, d.source.y, -1],
        getTargetPosition: (d: any) => [d.target.x, d.target.y, -1],
        getColor: [205, 34, 31, 72],
        getWidth: 1.1,
        widthUnits: 'pixels',
        pickable: false,
      }));
    }

    mapLayers.push(new ScatterplotLayer({
      id: `venture-points-${viewMode}-${activeThesis}`,
      data: visiblePoints,
      getPosition: (point: Point) => [point.x, point.y, 0],
      radiusUnits: 'pixels',
      getRadius: (point: Point) => {
        const scored = scoreById.get(point.id);
        const base = Math.max(1.8, Math.min(6, 2 + zoom * 0.62));
        if (selectedPoint?.id === point.id) return base * 2.2;
        if (scored && matchedIds.has(point.id)) return base + Math.min(6, scored.score / 4);
        return base;
      },
      getFillColor: getPointColor,
      getLineColor: (point: Point) => selectedPoint?.id === point.id ? [255, 255, 255, 255] : [255, 255, 255, 60],
      getLineWidth: (point: Point) => selectedPoint?.id === point.id ? 2 : 0,
      lineWidthUnits: 'pixels',
      pickable: true,
      stroked: true,
      filled: true,
      onClick: (info: any) => {
        if (!info.object) return;
        setSelectedPoint(scoreById.get(info.object.id) || info.object);
        setInsightTab('brief');
        setActiveNav('solutions');
        notify(`${info.object.name} selected`);
      },
      updateTriggers: {
        getRadius: [zoom, matchedIds.size, selectedPoint?.id, activeThesis],
        getFillColor: [viewMode, matchedIds.size, selectedPoint?.id, activeThesis],
        getLineColor: [selectedPoint?.id],
      },
    }));

    return mapLayers;
  }, [
    activeThesis,
    connectionData,
    matchedIds,
    notify,
    scoreById,
    selectedPoint,
    viewMode,
    visiblePoints,
    zoom,
  ]);

  const handleViewStateChange = useCallback(({ viewState: nextViewState }: any) => {
    setTimeout(() => {
      setViewState(nextViewState);
      setZoom(Math.round(nextViewState.zoom * 4) / 4);
    }, 0);

    return nextViewState;
  }, []);

  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#fff7f4] text-[#241b1b]">
        <div className="rounded-full border border-[#eadbd6] bg-white/80 px-5 py-3 text-sm text-[#8f7770] shadow-sm">
          Loading venture map
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#fff7f4] text-[#241b1b]">
        <div className="w-full max-w-md rounded-[22px] border border-[#f0d5ce] bg-white/85 p-8 shadow-sm">
          <h1 className="mb-2 text-2xl font-normal">Could not load the dataset</h1>
          <p className="mb-5 text-sm leading-6 text-[#806b64]">{error}</p>
          <button
            onClick={fetchPoints}
            className="rounded-full bg-[#221918] px-5 py-2.5 text-sm font-medium text-white"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="h-screen overflow-hidden bg-[#fff7f4] text-[#241b1b]">
      <div className="pointer-events-none fixed inset-x-0 top-0 z-0 h-[420px] bg-[linear-gradient(180deg,#fffaf8_0%,#fff7f4_54%,#ffe8df_100%)]" />
      <div className="pointer-events-none fixed inset-x-0 bottom-0 z-0 h-[45vh] bg-[radial-gradient(circle_at_50%_0%,rgba(255,210,198,0.78),rgba(205,34,31,0.18)_46%,rgba(121,20,18,0.52)_100%)]" />

      <header className="relative z-20 flex h-[76px] items-center justify-center">
        <motion.div
          initial={{ opacity: 0, y: -8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="flex items-center gap-2 rounded-full border border-[#eadbd6] bg-white/72 px-3 py-2 text-sm text-[#776761] shadow-[0_18px_60px_rgba(80,36,28,0.08)] backdrop-blur-xl"
        >
          {NAV_ITEMS.map((item) => (
            <motion.button
              key={item.key}
              type="button"
              onClick={() => handleNavAction(item.key)}
              className={`rounded-full px-4 py-2 transition ${
                activeNav === item.key
                  ? 'bg-white text-[#241b1b] shadow-sm'
                  : 'text-[#776761] hover:bg-white/55 hover:text-[#241b1b]'
              }`}
              {...BUTTON_MOTION}
            >
              {item.label}
            </motion.button>
          ))}
          <motion.button
            type="button"
            onClick={exportMemo}
            className="rounded-full bg-[#241b1b] px-5 py-2.5 font-medium text-white shadow-sm transition hover:bg-[#3a2b2a]"
            {...BUTTON_MOTION}
          >
            Export memo
          </motion.button>
        </motion.div>
      </header>

      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: -8, x: '-50%' }}
            animate={{ opacity: 1, y: 0, x: '-50%' }}
            exit={{ opacity: 0, y: -8, x: '-50%' }}
            transition={{ duration: 0.18 }}
            className="pointer-events-none fixed left-1/2 top-[86px] z-50 rounded-full border border-[#eadbd6] bg-[#241b1b] px-4 py-2 text-sm text-white shadow-[0_18px_50px_rgba(80,36,28,0.18)]"
          >
            {toast}
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {isMemoOpen && (
          <motion.div
            className="fixed inset-0 z-40 flex items-center justify-center bg-[#241b1b]/28 px-5 backdrop-blur-sm"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
          >
            <motion.div
              className="flex max-h-[78vh] w-full max-w-3xl flex-col overflow-hidden rounded-[30px] border border-[#eadbd6] bg-[#fffaf8] shadow-[0_32px_90px_rgba(36,27,27,0.22)]"
              initial={{ opacity: 0, y: 18, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 12, scale: 0.98 }}
              transition={{ duration: 0.22 }}
            >
              <div className="flex items-center justify-between gap-4 border-b border-[#f0e3df] px-6 py-5">
                <div>
                  <p className="text-[11px] font-medium uppercase tracking-[0.18em] text-[#c62924]">Exported memo</p>
                  <h2 className="mt-1 text-2xl font-light text-[#241b1b]">Investment brief preview</h2>
                </div>
                <div className="flex items-center gap-2">
                  <motion.button
                    type="button"
                    onClick={() => {
                      downloadMemo(memoPreview);
                      notify('Memo download started');
                    }}
                    className="rounded-full bg-[#d72721] px-4 py-2 text-sm font-medium text-white shadow-[0_12px_28px_rgba(215,39,33,0.20)] transition hover:bg-[#bd211c]"
                    {...BUTTON_MOTION}
                  >
                    Download
                  </motion.button>
                  <motion.button
                    type="button"
                    onClick={copyMemo}
                    className="rounded-full border border-[#eadbd6] bg-white px-4 py-2 text-sm font-medium text-[#2b2422] transition hover:border-[#d7372f]"
                    {...BUTTON_MOTION}
                  >
                    Copy
                  </motion.button>
                  <motion.button
                    type="button"
                    onClick={() => setIsMemoOpen(false)}
                    className="rounded-full border border-[#eadbd6] bg-white px-4 py-2 text-sm font-medium text-[#2b2422] transition hover:border-[#d7372f]"
                    {...BUTTON_MOTION}
                  >
                    Close
                  </motion.button>
                </div>
              </div>
              <textarea
                ref={memoTextRef}
                readOnly
                value={memoPreview}
                className="clean-scroll flex-1 resize-none overflow-auto border-0 bg-transparent px-6 py-5 text-[13px] font-light leading-6 text-[#4f423e] outline-none"
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <main className="relative z-10 mx-auto flex h-[calc(100vh-76px)] max-w-[1680px] flex-col px-5 pb-5 2xl:px-8 2xl:pb-8">
        <section className="grid min-h-[160px] grid-cols-[minmax(0,1fr)_340px] gap-6 pb-5 pt-1 2xl:min-h-[190px] 2xl:grid-cols-[minmax(0,1fr)_430px] 2xl:gap-8 2xl:pb-7">
          <div className="flex flex-col justify-end">
            <p className="mb-3 text-[12px] font-medium uppercase tracking-[0.22em] text-[#c62924] 2xl:mb-4">Venture Thesis Map</p>
            <h1 className="max-w-[930px] text-[50px] font-light leading-[0.98] tracking-normal text-[#2b2422] 2xl:text-[64px]">
              Map conviction before the Monday partner meeting.
            </h1>
          </div>

          <div className="flex items-end">
            <p className="max-w-[420px] text-[16px] font-light leading-7 text-[#5f504b] 2xl:text-[19px] 2xl:leading-8">
              Turn a thesis into comps, market density, white-space hints, and diligence questions without digging through a database.
            </p>
          </div>
        </section>

        <section className="grid min-h-0 flex-1 grid-cols-[290px_minmax(420px,1fr)_330px] gap-4 2xl:grid-cols-[330px_minmax(620px,1fr)_390px] 2xl:gap-6">
          <aside className="min-h-0 overflow-hidden rounded-[30px] border border-[#eadbd6] bg-white/82 shadow-[0_24px_70px_rgba(86,36,26,0.08)] backdrop-blur-xl">
            <div className="flex h-full flex-col">
              <div className="border-b border-[#f0e3df] px-6 py-5">
                <p className="text-[11px] font-medium uppercase tracking-[0.18em] text-[#c62924]">Thesis builder</p>
                <h2 className="mt-2 text-[22px] font-light leading-7 2xl:text-[25px] 2xl:leading-8">Define the market you want to pressure-test.</h2>
              </div>

              <div className="clean-scroll flex-1 overflow-y-auto px-6 py-5">
                <label className="mb-2 block text-sm text-[#65554f]">Investment thesis</label>
                <textarea
                  value={thesisDraft}
                  onChange={(event) => setThesisDraft(event.target.value)}
                  rows={4}
                  className="w-full resize-none rounded-[20px] border border-[#ecdcd7] bg-[#fffaf8] px-4 py-3 text-[15px] font-light leading-7 outline-none transition focus:border-[#d7372f] focus:bg-white"
                />

                <div className="mt-4 space-y-2">
                  {THESIS_EXAMPLES.map((example) => (
                    <motion.button
                      key={example}
                      type="button"
                      onClick={() => applyExample(example)}
                      className="w-full rounded-full border border-[#f0e0db] bg-white px-4 py-2.5 text-left text-[13px] leading-5 text-[#65554f] transition hover:border-[#e13a31] hover:text-[#2b2422]"
                      {...BUTTON_MOTION}
                    >
                      {example}
                    </motion.button>
                  ))}
                </div>

                <div className="mt-5 grid grid-cols-[1fr_auto] gap-2">
                  <motion.button
                    type="button"
                    onClick={runThesis}
                    className="rounded-full bg-[#d72721] px-5 py-3 text-sm font-medium text-white shadow-[0_12px_28px_rgba(215,39,33,0.22)] transition hover:bg-[#bd211c]"
                    {...BUTTON_MOTION}
                  >
                    Map thesis
                  </motion.button>
                  <motion.button
                    type="button"
                    onClick={focusThesis}
                    disabled={!matchCenter}
                    className="rounded-full border border-[#eadbd6] bg-white px-5 py-3 text-sm font-medium text-[#2b2422] transition hover:border-[#d7372f] disabled:cursor-not-allowed disabled:text-[#c8b9b4]"
                    {...BUTTON_MOTION}
                  >
                    Focus
                  </motion.button>
                </div>

                <div className="my-6 h-px bg-[#f0e3df]" />

                <div className="space-y-4">
                  <div>
                    <div className="mb-2 flex items-center justify-between text-sm">
                      <span className="text-[#65554f]">Minimum fit score</span>
                      <span className="tabular-nums text-[#c62924]">{minScore}</span>
                    </div>
                    <input
                      type="range"
                      min="2"
                      max="14"
                      value={minScore}
                      onChange={(event) => setMinScore(Number(event.target.value))}
                      className="accent-[#d72721]"
                    />
                  </div>

                  <div className="grid grid-cols-2 rounded-full border border-[#eadbd6] bg-[#fffaf8] p-1">
                    {(['thesis', 'outcome'] as ViewMode[]).map((mode) => (
                      <motion.button
                        key={mode}
                        type="button"
                        onClick={() => {
                          setViewMode(mode);
                          setActiveNav('market');
                          notify(mode === 'thesis' ? 'Thesis fit view opened' : 'Outcome view opened');
                        }}
                        className={`rounded-full px-4 py-2.5 text-sm transition ${
                          viewMode === mode
                            ? 'bg-[#241b1b] text-white shadow-sm'
                            : 'text-[#6d5c56] hover:text-[#241b1b]'
                        }`}
                        {...BUTTON_MOTION}
                      >
                        {mode === 'thesis' ? 'Thesis fit' : 'Outcomes'}
                      </motion.button>
                    ))}
                  </div>

                  <label className="flex items-center gap-3 rounded-full border border-[#f0e0db] bg-white px-4 py-3 text-sm text-[#65554f]">
                    <input
                      type="checkbox"
                      checked={showConnections}
                      onChange={(event) => {
                        setShowConnections(event.target.checked);
                        notify(event.target.checked ? 'Centroid links enabled' : 'Centroid links hidden');
                      }}
                      className="accent-[#d72721]"
                    />
                    Draw centroid links
                  </label>
                </div>

                <div className="my-6 h-px bg-[#f0e3df]" />

                <label className="mb-2 block text-sm text-[#65554f]">Search</label>
                <input
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Stripe, healthcare, API..."
                  className="w-full rounded-full border border-[#ecdcd7] bg-white px-4 py-3 text-sm outline-none transition placeholder:text-[#b8a8a3] focus:border-[#d7372f]"
                />

                <div className="mt-5">
                  <div className="mb-3 flex items-center justify-between">
                    <span className="text-sm text-[#65554f]">Top sectors</span>
                    {selectedTag && (
                      <motion.button
                        type="button"
                        onClick={() => {
                          setSelectedTag(null);
                          notify('Sector filter cleared');
                        }}
                        className="text-sm font-medium text-[#c62924]"
                        {...BUTTON_MOTION}
                      >
                        Clear
                      </motion.button>
                    )}
                  </div>
                  <div className="space-y-1.5">
                    {visibleTopTags.map((tag) => (
                      <motion.button
                        key={tag.tag}
                        type="button"
                        onClick={() => {
                          const isClearing = tag.tag === selectedTag;
                          setSelectedTag(isClearing ? null : tag.tag);
                          notify(isClearing ? 'Sector filter cleared' : `${tag.tag} sector selected`);
                        }}
                        className={`flex w-full items-center justify-between rounded-full px-4 py-2.5 text-left text-sm transition ${
                          selectedTag === tag.tag
                            ? 'bg-[#ffe8df] text-[#92221d]'
                            : 'bg-white text-[#5f504b] hover:bg-[#fff0ec]'
                        }`}
                        {...BUTTON_MOTION}
                      >
                        <span className="truncate pr-3">{tag.tag}</span>
                        <span className="tabular-nums text-[#b19d96]">{tag.count}</span>
                      </motion.button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </aside>

          <section className="min-h-0 overflow-hidden rounded-[34px] border border-[#eadbd6] bg-white/78 p-4 shadow-[0_30px_80px_rgba(86,36,26,0.10)] backdrop-blur-xl">
            <div className="relative h-full overflow-hidden rounded-[26px] bg-[linear-gradient(180deg,#fffaf8_0%,#fff3ef_54%,#ffd7cc_100%)]">
              <DeckGL
                views={new OrthographicView()}
                viewState={viewState}
                controller={{ doubleClickZoom: false, touchRotate: false }}
                layers={layers}
                onViewStateChange={handleViewStateChange}
                getTooltip={({ object }) => {
                  if (!object) return null;
                  const scored = scoreById.get(object.id);
                  return {
                    text: [
                      object.name,
                      object.one_liner || '',
                      scored ? `Fit: ${fitScoreLabel(scored.score)} (${scored.score.toFixed(1)})` : '',
                      object.tags?.slice(0, 5).join(', ') || '',
                    ].filter(Boolean).join('\n'),
                  };
                }}
                useDevicePixels={false}
                getCursor={({ isDragging }) => isDragging ? 'grabbing' : 'grab'}
                style={{ position: 'absolute', width: '100%', height: '100%' }}
              />

              <div className="pointer-events-none absolute inset-x-6 top-6 grid grid-cols-4 gap-3">
                {[
                  ['Matched', analysis.matches.length],
                  ['Exits/public', exitSignal],
                  ['Active', analysis.outcome.active],
                  ['View', densityLabel(analysis.matches.length)],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-[22px] border border-white/70 bg-white/75 px-4 py-3 shadow-[0_18px_50px_rgba(94,40,30,0.08)] backdrop-blur-xl">
                    <div className="text-[11px] uppercase tracking-[0.14em] text-[#9b837b]">{label}</div>
                    <div className="mt-1 text-[17px] font-normal leading-5 text-[#2b2422]">{value}</div>
                  </div>
                ))}
              </div>

              <div className="pointer-events-none absolute bottom-6 left-6 flex flex-wrap gap-2 rounded-full border border-white/70 bg-white/80 px-3 py-2 text-xs text-[#6d5c56] shadow-[0_18px_50px_rgba(94,40,30,0.08)] backdrop-blur-xl">
                <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full bg-[#cd221f]" /> High fit</span>
                <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full bg-[#ee5c48]" /> Medium fit</span>
                <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full bg-[#bfa9a2]" /> Context</span>
              </div>
            </div>
          </section>

          <aside className="min-h-0 overflow-hidden rounded-[30px] border border-[#eadbd6] bg-white/84 shadow-[0_24px_70px_rgba(86,36,26,0.08)] backdrop-blur-xl">
            <div className="flex h-full flex-col">
              <div className="border-b border-[#f0e3df] px-6 py-5">
                <p className="text-[11px] font-medium uppercase tracking-[0.18em] text-[#c62924]">Investment brief</p>
                <h2 className="mt-2 text-[21px] font-light leading-7 2xl:text-[25px] 2xl:leading-8">{activeThesis}</h2>
              </div>

              <div className="border-b border-[#f0e3df] px-4 py-3">
                <div className="grid grid-cols-4 rounded-full bg-[#fff2ee] p-1">
                  {([
                    ['brief', 'Brief'],
                    ['comps', 'Comps'],
                    ['signals', 'Signals'],
                    ['questions', 'Q&A'],
                  ] as [InsightTab, string][]).map(([tab, label]) => (
                    <motion.button
                      key={tab}
                      type="button"
                      onClick={() => {
                        setInsightTab(tab);
                        setActiveNav(tab === 'comps' ? 'comps' : tab === 'questions' ? 'diligence' : 'solutions');
                        notify(`${label} panel opened`);
                      }}
                      className={`rounded-full px-2 py-2 text-sm transition ${
                        insightTab === tab ? 'bg-white text-[#c62924] shadow-sm' : 'text-[#7e6861] hover:text-[#241b1b]'
                      }`}
                      {...BUTTON_MOTION}
                    >
                      {label}
                    </motion.button>
                  ))}
                </div>
              </div>

              <div className="clean-scroll flex-1 overflow-y-auto px-6 py-5">
                <AnimatePresence mode="wait">
                  {insightTab === 'brief' && (
                  <motion.div key="brief" className="space-y-5" {...PANEL_MOTION}>
                    <section>
                      <h3 className="mb-2 text-[12px] font-medium uppercase tracking-[0.16em] text-[#a38c84]">Readout</h3>
                      <p className="text-[15px] font-light leading-7 text-[#5f504b]">
                        {analysis.matches.length >= 120
                          ? 'The thesis maps into a visibly crowded category. The useful question is not whether companies exist, but whether the wedge avoids incumbent gravity.'
                          : analysis.matches.length >= 35
                            ? 'The thesis has enough company density for pattern matching without looking fully picked over.'
                            : 'The thesis has sparse YC precedent. That can be interesting, but diligence should focus on market timing and buyer pull.'}
                      </p>
                    </section>

                    <div className="grid grid-cols-2 gap-3">
                      <div className="rounded-[22px] bg-[#fff2ee] p-4">
                        <div className="text-[12px] text-[#a38c84]">Outcome signal</div>
                        <div className="mt-1 text-3xl font-light text-[#c62924]">{exitSignal}</div>
                      </div>
                      <div className="rounded-[22px] bg-[#fff2ee] p-4">
                        <div className="text-[12px] text-[#a38c84]">Density</div>
                        <div className="mt-1 text-lg font-light leading-6">{densityLabel(analysis.matches.length)}</div>
                      </div>
                    </div>

                    {selectedPoint && (
                      <section className="rounded-[24px] border border-[#f0e0db] bg-white p-4">
                        <h3 className="mb-2 text-[12px] font-medium uppercase tracking-[0.16em] text-[#a38c84]">Selected company</h3>
                        <div className="text-lg font-normal">{selectedPoint.name}</div>
                        <p className="mt-2 text-sm font-light leading-6 text-[#6d5c56]">
                          {selectedPoint.long_description || selectedPoint.one_liner || 'No description available.'}
                        </p>
                        {selectedScoredPoint && (
                          <div className="mt-3 text-xs text-[#9b837b]">
                            Match reasons: {selectedScoredPoint.reasons.length ? selectedScoredPoint.reasons.join(' | ') : 'keyword overlap'}
                          </div>
                        )}
                      </section>
                    )}

                    <section>
                      <h3 className="mb-3 text-[12px] font-medium uppercase tracking-[0.16em] text-[#a38c84]">Fast memo</h3>
                      <div className="space-y-2 text-sm font-light leading-6 text-[#5f504b]">
                        <p>Best comp: {analysis.topComps[0]?.name || 'None yet'}.</p>
                        <p>Most crowded sector: {analysis.crowdedZones[0]?.tag || 'No strong crowding signal'}.</p>
                        <p>Potential whitespace: {analysis.whiteSpaces[0]?.tag || 'Sharpen the thesis to expose smaller pockets'}.</p>
                      </div>
                    </section>
                  </motion.div>
                  )}

                  {insightTab === 'comps' && (
                  <motion.div key="comps" className="space-y-3" {...PANEL_MOTION}>
                    {analysis.topComps.map((point) => (
                      <motion.button
                        key={point.id}
                        type="button"
                        onClick={() => {
                          setSelectedPoint(point);
                          setInsightTab('brief');
                          setActiveNav('solutions');
                          notify(`${point.name} selected`);
                        }}
                        className="w-full rounded-[24px] border border-[#f0e0db] bg-white px-4 py-4 text-left transition hover:border-[#d7372f] hover:shadow-[0_18px_45px_rgba(110,38,28,0.08)]"
                        {...BUTTON_MOTION}
                      >
                        <div className="flex items-start justify-between gap-4">
                          <div>
                            <div className="text-[16px] font-normal">{point.name}</div>
                            <div className="mt-1 text-sm font-light leading-6 text-[#6d5c56]">{point.one_liner || 'No one-liner available'}</div>
                          </div>
                          <div className="shrink-0 text-right text-xs">
                            <div className="font-medium text-[#c62924]">{fitScoreLabel(point.score)}</div>
                            <div className="tabular-nums text-[#a38c84]">{point.score.toFixed(1)}</div>
                          </div>
                        </div>
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {point.tags?.slice(0, 4).map((tag) => (
                            <span key={tag} className="rounded-full border border-[#f0e0db] px-2.5 py-1 text-[11px] text-[#7e6861]">
                              {tag}
                            </span>
                          ))}
                        </div>
                      </motion.button>
                    ))}
                  </motion.div>
                  )}

                  {insightTab === 'signals' && (
                  <motion.div key="signals" className="space-y-6" {...PANEL_MOTION}>
                    <SignalGroup title="Crowded zones" signals={analysis.crowdedZones} tone="red" />
                    <SignalGroup title="White-space hints" signals={analysis.whiteSpaces} tone="soft" />
                    <SignalGroup title="Failure watchlist" signals={analysis.riskZones} tone="dark" />
                  </motion.div>
                  )}

                  {insightTab === 'questions' && (
                  <motion.ol key="questions" className="space-y-3" {...PANEL_MOTION}>
                    {diligenceQuestions.map((question, index) => (
                      <li key={question} className="rounded-[24px] border border-[#f0e0db] bg-white p-4">
                        <div className="mb-2 text-[12px] font-medium uppercase tracking-[0.16em] text-[#c62924]">Question {index + 1}</div>
                        <p className="text-[15px] font-light leading-7 text-[#5f504b]">{question}</p>
                      </li>
                    ))}
                  </motion.ol>
                  )}
                </AnimatePresence>
              </div>
            </div>
          </aside>
        </section>
      </main>
    </div>
  );
}

function SignalGroup({ title, signals, tone }: { title: string; signals: SignalStat[]; tone: 'red' | 'soft' | 'dark' }) {
  const styles = {
    red: 'border-[#f0d1ca] bg-[#fff2ee] text-[#92221d]',
    soft: 'border-[#f2ddd5] bg-[#fffaf8] text-[#6d3a30]',
    dark: 'border-[#eadbd6] bg-[#2b2422] text-white',
  };

  return (
    <section>
      <h3 className="mb-3 text-[12px] font-medium uppercase tracking-[0.16em] text-[#a38c84]">{title}</h3>
      <div className="space-y-2">
        {signals.map((signal) => (
          <div key={signal.tag} className={`rounded-[22px] border px-4 py-3 ${styles[tone]}`}>
            <div className="flex items-center justify-between gap-4 text-sm">
              <span className="font-medium">{signal.tag}</span>
              <span className="tabular-nums opacity-70">{signal.total} total</span>
            </div>
            <div className="mt-1 text-xs leading-5 opacity-75">
              {signal.matched} thesis matches, {percent(signal.successRate)} acquired/public, {percent(signal.inactiveRate)} inactive.
            </div>
          </div>
        ))}
        {!signals.length && (
          <p className="rounded-[22px] border border-[#f0e0db] bg-white px-4 py-3 text-sm font-light text-[#7e6861]">
            No strong signal above the current threshold.
          </p>
        )}
      </div>
    </section>
  );
}

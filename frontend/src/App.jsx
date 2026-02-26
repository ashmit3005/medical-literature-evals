import { useState, useCallback, useEffect, useRef } from 'react'
import { Routes, Route } from 'react-router-dom'
import { useSimulation } from './hooks/useSimulation'
import {
  Activity, Play, Square, Wifi, WifiOff, ChevronDown, ChevronLeft, ChevronRight,
  AlertTriangle, Brain, Heart, Wind, Search, BookOpen, ExternalLink,
  Lightbulb, Eye, MessageSquare, User, Stethoscope, FlaskConical, HelpCircle, X, ZoomIn, ZoomOut
} from 'lucide-react'

const TASK_META = {
  stress: { label: 'Stress Triage', icon: Brain, accentBorder: 'border-indigo-500/30', accentBg: 'bg-indigo-500/5', accentText: 'text-indigo-400', color: '#818cf8' },
  arrhythmia: { label: 'Cardiac Arrhythmia', icon: Heart, accentBorder: 'border-rose-500/30', accentBg: 'bg-rose-500/5', accentText: 'text-rose-400', color: '#fb7185' },
  respiratory: { label: 'Respiratory Rate', icon: Wind, accentBorder: 'border-cyan-500/30', accentBg: 'bg-cyan-500/5', accentText: 'text-cyan-400', color: '#22d3ee' },
}
const STATE_DOT = { stress: 'bg-red-500', baseline: 'bg-emerald-500', amusement: 'bg-amber-500', normal: 'bg-emerald-500', ventricular: 'bg-red-500', supraventricular: 'bg-amber-500', tachypnea: 'bg-orange-500', bradypnea: 'bg-blue-500', distress: 'bg-red-500' }
const PROB_BAR = { baseline: 'bg-emerald-500', stress: 'bg-red-500', amusement: 'bg-amber-500', normal: 'bg-emerald-500', ventricular: 'bg-red-500', supraventricular: 'bg-amber-500' }

const channel = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('clinical-triage') : null
let sharedState = { windows: [], currentWindow: null, processing: false, processingStage: '', sessionComplete: false, totalWindows: 0, allInsights: [], knowledgeGraph: null, kgStats: null, deepRag: null, allNotes: [], reasoningTraces: [], kgChanges: [], faissAvailable: false }
let listeners = new Set()
function broadcast() { if (channel) channel.postMessage({ type: 'state', data: sharedState }) }
function notifyListeners() { listeners.forEach(fn => fn({ ...sharedState })) }
function useSharedState() {
  const [s, setS] = useState({ ...sharedState })
  useEffect(() => { listeners.add(setS); return () => listeners.delete(setS) }, [])
  return s
}

// ── TaskPanel ────────────────────────────────────────────────────────

function TaskPanel({ task, data }) {
  const meta = TASK_META[task] || TASK_META.stress
  const Icon = meta.icon
  const dot = STATE_DOT[data.predicted_state] || 'bg-zinc-500'
  const conf = Math.round(data.confidence * 100)
  const ok = data.predicted_state === data.ground_truth

  return (
    <div className={`rounded-xl border ${meta.accentBorder} ${meta.accentBg} p-5 space-y-3`}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2"><Icon className={`w-4 h-4 ${meta.accentText}`} /><span className={`text-xs font-medium ${meta.accentText}`}>{meta.label}</span></div>
        {data.escalation_risk && <span className="flex items-center gap-1 text-red-400 text-[10px]"><AlertTriangle className="w-3 h-3" />ESCALATION</span>}
      </div>
      <div className="flex items-end justify-between">
        <div><div className="flex items-center gap-2"><span className={`w-2.5 h-2.5 rounded-full ${dot}`} /><span className="text-xl font-bold text-zinc-100 uppercase">{data.predicted_state}</span></div>
          <span className={`text-[10px] ${ok ? 'text-emerald-400' : 'text-red-400'}`}>truth: {data.ground_truth} {ok ? '✓' : '✗'}</span></div>
        <div className="text-right"><div className="text-2xl font-bold text-zinc-100">{conf}%</div><div className="text-[10px] text-zinc-500">confidence</div></div>
      </div>
      <div className="h-1 bg-zinc-800 rounded-full overflow-hidden"><div className={`h-full rounded-full transition-all duration-700 ${dot}`} style={{ width: `${conf}%` }} /></div>
      {task === 'respiratory' ? (
        <div className="flex gap-6 text-xs">
          <div><span className="text-zinc-500">Rate </span><span className="text-cyan-400 font-semibold">{data.probabilities?.respiratory_rate?.toFixed(1)}</span><span className="text-zinc-600"> bpm</span></div>
          <div><span className="text-zinc-500">Risk </span><span className="text-orange-400 font-semibold">{((data.probabilities?.risk_score || 0) * 100).toFixed(0)}%</span></div>
        </div>
      ) : (
        <div className="flex gap-3">{Object.entries(data.probabilities || {}).map(([k, v]) => (
          <div key={k} className="flex-1"><div className="flex justify-between text-[10px] mb-0.5"><span className="text-zinc-500 capitalize">{k}</span><span className="text-zinc-400">{Math.round(v * 100)}%</span></div>
            <div className="h-1 bg-zinc-800 rounded-full overflow-hidden"><div className={`h-full ${PROB_BAR[k] || 'bg-zinc-600'} rounded-full`} style={{ width: `${v * 100}%` }} /></div></div>
        ))}</div>
      )}
      <div className="space-y-2 pt-2 border-t border-zinc-800/50">
        <p className="text-xs text-zinc-300 leading-relaxed">{data.explanation?.summary}</p>
        {data.explanation?.clinical_note && <p className="text-[10px] text-amber-400/80">{data.explanation.clinical_note}</p>}
      </div>
      {data.top_features?.length > 0 && (
        <div className="space-y-1 pt-1">{data.top_features.slice(0, 3).map((f, i) => (
          <div key={i} className="flex items-center gap-2 text-[10px]">
            <span className="text-zinc-500 w-24 truncate font-mono">{f.feature}</span>
            <div className="flex-1 h-0.5 bg-zinc-800 rounded-full overflow-hidden"><div className="h-full bg-zinc-600 rounded-full" style={{ width: `${Math.min(Math.abs(f.z_score) / 3 * 100, 100)}%` }} /></div>
            <span className={`w-10 text-right font-mono ${f.z_score > 1 ? 'text-red-400' : f.z_score < -1 ? 'text-blue-400' : 'text-zinc-600'}`}>{f.z_score > 0 ? '+' : ''}{f.z_score.toFixed(1)}σ</span>
          </div>
        ))}</div>
      )}
      {(data.explanation?.citations || []).length > 0 && (
        <div className="space-y-1.5 pt-1"><div className="text-[10px] uppercase tracking-wider text-zinc-600 font-medium">Evidence</div>
          {data.explanation.citations.map((c, i) => <div key={i} className="rounded-lg bg-zinc-800/40 border border-zinc-700/20 px-3 py-2"><div className="text-[10px] font-medium text-zinc-300">[{c.citation_key}]</div><p className="text-[10px] text-zinc-500 leading-relaxed mt-0.5">{c.finding}</p></div>)}
        </div>
      )}
    </div>
  )
}

// ── Persona-specific Note Cards ──────────────────────────────────────

function NurseCard({ note }) {
  const d = note.data || {}
  const lvl = { routine: 'text-emerald-400', watch: 'text-amber-400', urgent: 'text-red-400' }
  return (
    <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <User className="w-3.5 h-3.5 text-emerald-400" />
        <span className="text-[10px] font-semibold uppercase text-emerald-400">Nurse</span>
        <span className="text-[9px] text-zinc-600 px-1.5 py-0.5 rounded bg-zinc-800/50">vitals</span>
        <span className={`text-[9px] ml-auto font-semibold ${lvl[d.alert_level] || 'text-zinc-500'}`}>{(d.alert_level || 'routine').toUpperCase()}</span>
      </div>
      {d.vitals?.length > 0 && (
        <div className="grid grid-cols-3 gap-1">{d.vitals.slice(0, 6).map((v, i) => {
          const c = v.status === 'high' ? 'text-red-400 bg-red-500/10 border-red-500/20' : v.status === 'low' ? 'text-blue-400 bg-blue-500/10 border-blue-500/20' : 'text-zinc-400 bg-zinc-800/30 border-zinc-700/20'
          return <div key={i} className={`rounded border px-2 py-1 text-center ${c}`}><div className="text-[8px] text-zinc-500 truncate">{v.name}</div><div className="text-[10px] font-mono font-semibold">{v.z_score > 0 ? '+' : ''}{v.z_score}σ</div></div>
        })}</div>
      )}
      {d.flags?.length > 0 && <div className="flex flex-wrap gap-1">{d.flags.map((f, i) => <span key={i} className="text-[8px] px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20">{f}</span>)}</div>}
      <div className="text-[10px] text-emerald-300/70 font-mono">{d.brief}</div>
    </div>
  )
}

function ResearcherCard({ note }) {
  const d = note.data || {}
  const p = d.paper
  return (
    <div className="rounded-lg border border-violet-500/20 bg-violet-500/5 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <FlaskConical className="w-3.5 h-3.5 text-violet-400" />
        <span className="text-[10px] font-semibold uppercase text-violet-400">Researcher</span>
        <span className="text-[9px] text-zinc-600 px-1.5 py-0.5 rounded bg-zinc-800/50">literature</span>
        <span className="text-[9px] text-zinc-600 ml-auto">{Math.round((note.confidence || 0) * 100)}%</span>
      </div>
      {p && p.pmid ? (
        <div className="rounded border border-violet-500/10 bg-zinc-900/40 px-2.5 py-2 space-y-1">
          <a href={`https://pubmed.ncbi.nlm.nih.gov/${p.pmid}/`} target="_blank" rel="noopener noreferrer" className="text-[10px] text-violet-300 hover:text-violet-200 font-medium flex items-center gap-1">{p.title} <ExternalLink className="w-2.5 h-2.5 shrink-0" /></a>
          <div className="text-[9px] text-zinc-500">{p.first_author} et al. ({p.year}) — PMID {p.pmid} — relevance {p.relevance_score}</div>
        </div>
      ) : <div className="text-[10px] text-zinc-600 italic">No matching paper found</div>}
      {d.key_finding && <p className="text-[10px] text-violet-300/60 italic leading-relaxed">"{d.key_finding}..."</p>}
      {d.current_observation && <div className="text-[10px] text-zinc-400"><span className="text-zinc-600">Observation:</span> {d.current_observation}</div>}
      {d.open_questions?.length > 0 && <div className="space-y-0.5 pt-1">{d.open_questions.filter(Boolean).map((q, i) => <div key={i} className="text-[9px] text-violet-400/50 pl-2 border-l border-violet-500/20">? {q}</div>)}</div>}
    </div>
  )
}

function PhysicianCard({ note }) {
  const d = note.data || {}
  const urg = { routine: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20', urgent: 'bg-amber-500/10 text-amber-400 border-amber-500/20', emergency: 'bg-red-500/10 text-red-400 border-red-500/20' }
  return (
    <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <Stethoscope className="w-3.5 h-3.5 text-amber-400" />
        <span className="text-[10px] font-semibold uppercase text-amber-400">Physician</span>
        <span className="text-[9px] text-zinc-600 px-1.5 py-0.5 rounded bg-zinc-800/50">SOAP</span>
        <span className={`text-[9px] ml-auto px-1.5 py-0.5 rounded border font-semibold ${urg[d.urgency] || urg.routine}`}>{(d.urgency || 'routine').toUpperCase()}</span>
      </div>
      <div className="space-y-1.5 text-[10px]">
        {d.subjective && <div><span className="text-amber-500/60 font-semibold">S:</span> <span className="text-zinc-400">{d.subjective}</span></div>}
        {d.objective && <div><span className="text-amber-500/60 font-semibold">O:</span> <span className="text-zinc-400">{d.objective}</span></div>}
        {d.assessment && <div><span className="text-amber-500/60 font-semibold">A:</span> <span className="text-amber-300/80">{d.assessment}</span></div>}
        {d.plan && <div><span className="text-amber-500/60 font-semibold">P:</span> <span className="text-zinc-400">{d.plan}</span></div>}
      </div>
      {d.ddx?.length > 0 && <div className="flex flex-wrap gap-1 pt-0.5">{d.ddx.map((dx, i) => <span key={i} className="text-[8px] px-1.5 py-0.5 rounded bg-zinc-800/50 text-zinc-400 border border-zinc-700/30">{dx}</span>)}</div>}
    </div>
  )
}

function NoteCard({ note, trace }) {
  const Card = note.persona === 'nurse' ? NurseCard : note.persona === 'researcher' ? ResearcherCard : PhysicianCard
  const reasoning = note.reasoning || {}
  return (
    <div className="space-y-1.5">
      <Card note={note} />
      {reasoning.steps?.length > 0 && (
        <div className="pl-3 space-y-0.5">{reasoning.steps.map((s, i) => (
          <div key={i} className="flex items-center gap-1.5 text-[9px]">
            <span className={`px-1 py-0.5 rounded text-[8px] font-mono ${
              s.step === 'check' || s.step === 'search' || s.step === 'observe' ? 'bg-zinc-800 text-zinc-400' :
              s.step === 'flag' || s.step === 'compare' || s.step === 'assess' ? 'bg-zinc-800 text-amber-400' :
              'bg-zinc-800 text-emerald-400'
            }`}>{s.step}</span>
            <span className="text-zinc-600 truncate">{s.detail}</span>
          </div>
        ))}</div>
      )}
      {trace && <div className="pl-3 text-[8px] text-zinc-600">CoT: {trace.steps?.length || 0} steps → {trace.insights_produced || 0} insights</div>}
    </div>
  )
}

// ── Force-directed KG ────────────────────────────────────────────────

function ForceGraph({ graphData, width = 700, height = 480 }) {
  const [positions, setPositions] = useState({})
  const [transform, setTransform] = useState({ x: 0, y: 0, scale: 1 })
  const [dragging, setDragging] = useState(false)
  const dragRef = useRef({ sx: 0, sy: 0, tx: 0, ty: 0 })
  const [hovered, setHovered] = useState(null)

  useEffect(() => {
    if (!graphData?.nodes?.length) return
    const { nodes, edges } = graphData
    const pos = {}
    nodes.forEach((n, i) => {
      const a = (2 * Math.PI * i) / nodes.length
      const r = Math.min(width, height) * 0.35
      pos[n.id] = { x: width / 2 + r * Math.cos(a) + (Math.random() - 0.5) * 20, y: height / 2 + r * Math.sin(a) + (Math.random() - 0.5) * 20 }
    })
    let frame, iter = 0
    const run = () => {
      if (iter >= 180) { setPositions({ ...pos }); return }
      nodes.forEach(n => {
        let fx = 0, fy = 0
        nodes.forEach(m => {
          if (n.id === m.id) return
          const dx = pos[n.id].x - pos[m.id].x, dy = pos[n.id].y - pos[m.id].y
          const d = Math.max(Math.sqrt(dx * dx + dy * dy), 1)
          const f = 6000 / (d * d)
          fx += (dx / d) * f; fy += (dy / d) * f
        })
        edges.forEach(e => {
          const o = e.source === n.id ? e.target : e.target === n.id ? e.source : null
          if (!o || !pos[o]) return
          const dx = pos[o].x - pos[n.id].x, dy = pos[o].y - pos[n.id].y
          const d = Math.sqrt(dx * dx + dy * dy)
          const f = (d - 140) * 0.006
          fx += (dx / Math.max(d, 1)) * f; fy += (dy / Math.max(d, 1)) * f
        })
        fx += (width / 2 - pos[n.id].x) * 0.001; fy += (height / 2 - pos[n.id].y) * 0.001
        pos[n.id].x += fx * 0.7; pos[n.id].y += fy * 0.7
        pos[n.id].x = Math.max(50, Math.min(width - 50, pos[n.id].x))
        pos[n.id].y = Math.max(40, Math.min(height - 40, pos[n.id].y))
      })
      iter++
      if (iter % 10 === 0) setPositions({ ...pos })
      frame = requestAnimationFrame(run)
    }
    frame = requestAnimationFrame(run)
    return () => cancelAnimationFrame(frame)
  }, [graphData, width, height])

  const onWheel = useCallback(e => { e.preventDefault(); setTransform(p => ({ ...p, scale: Math.max(0.3, Math.min(4, p.scale * (e.deltaY > 0 ? 0.92 : 1.08))) })) }, [])
  const onDown = useCallback(e => { if (e.button === 0) { setDragging(true); dragRef.current = { sx: e.clientX, sy: e.clientY, tx: transform.x, ty: transform.y } } }, [transform])
  const onMove = useCallback(e => { if (!dragging) return; const { sx, sy, tx, ty } = dragRef.current; setTransform(p => ({ ...p, x: tx + e.clientX - sx, y: ty + e.clientY - sy })) }, [dragging])
  const onUp = useCallback(() => setDragging(false), [])

  if (!graphData?.nodes?.length) return <div className="text-xs text-zinc-600 text-center py-16">Knowledge graph builds as insights accumulate</div>

  const maxW = Math.max(...graphData.nodes.map(n => n.weight || 0.1), 0.1)

  return (
    <div className="relative flex-1 min-h-0">
      <svg width="100%" height="100%" viewBox={`0 0 ${width} ${height}`} className="rounded-lg bg-zinc-900/40 border border-zinc-800 cursor-grab active:cursor-grabbing"
        onWheel={onWheel} onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} onMouseLeave={onUp}>
        <g transform={`translate(${transform.x},${transform.y}) scale(${transform.scale})`}>
          {graphData.edges.map((e, i) => {
            const s = positions[e.source], t = positions[e.target]
            if (!s || !t) return null
            const op = 0.12 + e.confidence * 0.65
            const sw = 0.6 + e.confidence * 2.2
            const h = hovered === i
            return <g key={i} onMouseEnter={() => setHovered(i)} onMouseLeave={() => setHovered(null)}>
              <line x1={s.x} y1={s.y} x2={t.x} y2={t.y} stroke={h ? '#a5b4fc' : '#4f46e5'} strokeWidth={h ? sw + 1 : sw} opacity={h ? 1 : op} strokeDasharray={e.count > 1 ? '' : '3 3'} />
              {h && e.conditions?.[0] && <text x={(s.x + t.x) / 2} y={(s.y + t.y) / 2 - 6} textAnchor="middle" fill="#a5b4fc" style={{ fontSize: Math.max(8, 9 / transform.scale) }}>{e.conditions[0].slice(0, 36)}</text>}
            </g>
          })}
          {graphData.nodes.map(n => {
            const p = positions[n.id]
            if (!p) return null
            const r = 5 + ((n.weight || 0) / maxW) * 12
            const multi = (n.tasks || []).length > 1
            const fill = multi ? '#fbbf24' : (TASK_META[n.tasks?.[0]]?.color || '#818cf8')
            return <g key={n.id}>
              <circle cx={p.x} cy={p.y} r={r} fill={fill} opacity={0.8} />
              {multi && <circle cx={p.x} cy={p.y} r={r + 2} fill="none" stroke="#fbbf24" strokeWidth={1} opacity={0.4} />}
              <text x={p.x} y={p.y + r + 11 / transform.scale} textAnchor="middle" fill="#d4d4d8" style={{ fontSize: Math.max(7, 9 / transform.scale) }}>{n.label}</text>
            </g>
          })}
        </g>
      </svg>
      <div className="absolute top-2 right-2 flex gap-1">
        <button onClick={() => setTransform(p => ({ ...p, scale: Math.min(4, p.scale * 1.3) }))} className="p-1 rounded bg-zinc-800/80 text-zinc-400 hover:text-zinc-200"><ZoomIn className="w-3.5 h-3.5" /></button>
        <button onClick={() => setTransform(p => ({ ...p, scale: Math.max(0.3, p.scale * 0.7) }))} className="p-1 rounded bg-zinc-800/80 text-zinc-400 hover:text-zinc-200"><ZoomOut className="w-3.5 h-3.5" /></button>
        <button onClick={() => setTransform({ x: 0, y: 0, scale: 1 })} className="px-1.5 py-1 rounded bg-zinc-800/80 text-zinc-400 hover:text-zinc-200 text-[9px]">Reset</button>
      </div>
    </div>
  )
}

// ── Legend ────────────────────────────────────────────────────────────

function LegendModal({ isOpen, onClose }) {
  if (!isOpen) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose}>
      <div className="bg-zinc-900 border border-zinc-700 rounded-xl p-5 w-[420px] max-h-[70vh] overflow-y-auto space-y-3" onClick={e => e.stopPropagation()}>
        <div className="flex items-center justify-between"><h3 className="text-sm font-semibold text-zinc-200">Knowledge Graph</h3><button onClick={onClose} className="text-zinc-500 hover:text-zinc-300"><X className="w-4 h-4" /></button></div>
        <div className="space-y-1.5 text-[10px] text-zinc-400">
          <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full" style={{ background: '#818cf8' }} /><span className="text-zinc-300">Stress</span></div>
          <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full" style={{ background: '#fb7185' }} /><span className="text-zinc-300">Arrhythmia</span></div>
          <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full" style={{ background: '#22d3ee' }} /><span className="text-zinc-300">Respiratory</span></div>
          <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full" style={{ background: '#fbbf24' }} /><span className="text-zinc-300">Cross-task</span></div>
        </div>
        <div className="space-y-1 text-[10px] text-zinc-400">
          <div><b className="text-zinc-300">Node size</b> = degree × avg confidence × log(frequency)</div>
          <div><b className="text-zinc-300">Edge opacity/width</b> = confidence (brighter = stronger)</div>
          <div><b className="text-zinc-300">Dashed</b> = single observation, <b className="text-zinc-300">solid</b> = confirmed</div>
          <div><b className="text-zinc-300">Hover edge</b> = shows conditions</div>
        </div>
        <div className="space-y-1 text-[10px] text-zinc-400">
          <div><b className="text-zinc-300">Scroll</b> = zoom, <b className="text-zinc-300">drag</b> = pan, <b className="text-zinc-300">Reset</b> = default view</div>
        </div>
      </div>
    </div>
  )
}

// ── SimulationPage ───────────────────────────────────────────────────

function SimulationPage() {
  const { start, stop, isConnected, isRunning } = useSimulation()
  const state = useSharedState()
  const [activeTaskIdx, setActiveTaskIdx] = useState(0)
  const [subjects, setSubjects] = useState([])
  const [selectedSubject, setSelectedSubject] = useState('')
  const [maxWindows, setMaxWindows] = useState(8)
  const [delaySeconds, setDelaySeconds] = useState(2)

  useEffect(() => {
    fetch('/subjects?task=stress').then(r => r.json()).then(d => { setSubjects(d); if (d.length) setSelectedSubject(d[0].id) }).catch(() => {})
    fetch('/index/status').then(r => r.json()).then(d => { sharedState.faissAvailable = d.built; notifyListeners() }).catch(() => {})
  }, [])

  const handleMessage = useCallback(data => {
    switch (data.type) {
      case 'session_start': Object.assign(sharedState, { windows: [], currentWindow: null, sessionComplete: false, totalWindows: data.total_windows, deepRag: null }); if (data.faiss_available) sharedState.faissAvailable = true; break
      case 'processing': sharedState.processing = true; sharedState.processingStage = data.stage || 'prediction'; break
      case 'prediction': sharedState.processing = false; sharedState.processingStage = ''; sharedState.currentWindow = data; sharedState.windows = [...sharedState.windows, data]; break
      case 'deep_rag': sharedState.deepRag = data; break
      case 'insights': sharedState.allInsights = [...sharedState.allInsights, ...(data.new_insights || [])]; sharedState.knowledgeGraph = data.knowledge_graph; sharedState.kgStats = data.kg_stats; break
      case 'feedback': sharedState.allNotes = [...sharedState.allNotes, ...(data.notes || [])]; sharedState.reasoningTraces = [...sharedState.reasoningTraces, ...(data.reasoning_traces || [])]; sharedState.knowledgeGraph = data.knowledge_graph; sharedState.kgStats = data.kg_stats; break
      case 'session_end': sharedState.processing = false; sharedState.sessionComplete = true; sharedState.kgStats = data.kg_stats; if (data.knowledge_graph) sharedState.knowledgeGraph = data.knowledge_graph; break
    }
    notifyListeners(); broadcast()
  }, [])

  const handleStart = () => start({ subject: selectedSubject, max_windows: maxWindows, delay_seconds: delaySeconds }, handleMessage)
  const tasks = state.currentWindow?.tasks || {}
  const taskKeys = ['stress', 'arrhythmia', 'respiratory'].filter(t => tasks[t] && !tasks[t].error)
  const activeTask = taskKeys[activeTaskIdx] || taskKeys[0]
  const labels = { prediction: 'Running tasks...', deep_rag: 'Searching abstracts...', insights: 'Generating insights...', feedback: 'CoT reasoning...' }

  return (
    <div className="flex h-screen bg-zinc-950">
      <aside className="w-60 border-r border-zinc-800 flex flex-col shrink-0">
        <div className="px-4 py-4 border-b border-zinc-800"><div className="flex items-center gap-2"><div className="w-7 h-7 rounded-lg bg-indigo-500/20 flex items-center justify-center"><Activity className="w-3.5 h-3.5 text-indigo-400" /></div><div><h1 className="text-sm font-semibold text-zinc-100">Clinical Triage</h1><p className="text-[10px] text-zinc-500">Multi-Task Copilot</p></div></div></div>
        <div className="px-4 py-2 border-b border-zinc-800 flex items-center gap-2 text-[11px]">
          {isConnected ? <><Wifi className="w-3 h-3 text-emerald-400" /><span className="text-emerald-400">Connected</span></> : <><WifiOff className="w-3 h-3 text-zinc-600" /><span className="text-zinc-600">Disconnected</span></>}
          {state.processing && <span className="ml-auto text-indigo-400 animate-pulse text-[10px]">{labels[state.processingStage] || '...'}</span>}
        </div>
        <div className="px-4 py-3 border-b border-zinc-800 space-y-2.5">
          <label className="block"><span className="text-[10px] uppercase tracking-wider text-zinc-500 font-medium">Subject</span>
            <div className="relative mt-1"><select value={selectedSubject} onChange={e => setSelectedSubject(e.target.value)} disabled={isRunning} className="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-1.5 text-xs text-zinc-200 appearance-none disabled:opacity-50 focus:outline-none focus:border-indigo-500">{subjects.map(s => <option key={s.id} value={s.id}>{s.id} — {s.total_windows}w</option>)}</select><ChevronDown className="absolute right-2 top-1/2 -translate-y-1/2 w-3 h-3 text-zinc-500 pointer-events-none" /></div></label>
          <div className="grid grid-cols-2 gap-2">
            <label className="block"><span className="text-[10px] uppercase tracking-wider text-zinc-500 font-medium">Windows</span><input type="number" min={1} max={50} value={maxWindows} onChange={e => setMaxWindows(Number(e.target.value))} disabled={isRunning} className="mt-1 w-full bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 disabled:opacity-50 focus:outline-none focus:border-indigo-500" /></label>
            <label className="block"><span className="text-[10px] uppercase tracking-wider text-zinc-500 font-medium">Delay</span><input type="number" min={0} max={30} step={0.5} value={delaySeconds} onChange={e => setDelaySeconds(Number(e.target.value))} disabled={isRunning} className="mt-1 w-full bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 disabled:opacity-50 focus:outline-none focus:border-indigo-500" /></label>
          </div>
          {!isRunning ? <button onClick={handleStart} disabled={!selectedSubject} className="w-full flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-zinc-700 text-white text-xs font-medium rounded-lg px-3 py-2 transition-colors"><Play className="w-3 h-3" /> Run All Tasks</button>
            : <button onClick={stop} className="w-full flex items-center justify-center gap-2 bg-zinc-800 hover:bg-zinc-700 text-zinc-300 text-xs font-medium rounded-lg px-3 py-2 transition-colors border border-zinc-700"><Square className="w-3 h-3" /> Stop</button>}
        </div>
        <div className="px-4 py-2 border-b border-zinc-800"><button onClick={() => window.open('/advanced', 'adv', 'noopener')} className="flex items-center gap-2 text-[10px] w-full text-indigo-400 hover:text-indigo-300 font-medium"><Eye className="w-3 h-3" /> Open Advanced View <ExternalLink className="w-2.5 h-2.5 ml-auto" /></button></div>
        {state.windows.length > 0 && <div className="px-4 py-2 border-b border-zinc-800 grid grid-cols-3 gap-1 text-[10px] text-center">
          <div><span className="text-zinc-200 font-semibold">{state.windows.length}/{state.totalWindows}</span><br /><span className="text-zinc-600">windows</span></div>
          <div><span className="text-amber-400 font-semibold">{state.allInsights.length}</span><br /><span className="text-zinc-600">insights</span></div>
          <div><span className="text-violet-400 font-semibold">{state.allNotes.length}</span><br /><span className="text-zinc-600">notes</span></div>
        </div>}
        <div className="flex-1 overflow-y-auto px-4 py-2.5">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500 font-medium mb-1.5">Timeline</div>
          {state.windows.length === 0 ? <p className="text-[10px] text-zinc-700">No predictions yet</p> : <div className="space-y-0.5">{[...state.windows].reverse().map((w, i) => (
            <button key={i} onClick={() => { sharedState.currentWindow = w; notifyListeners() }} className={`w-full flex items-center gap-1.5 text-[10px] py-1 px-1.5 rounded transition-colors text-left ${w === state.currentWindow ? 'bg-zinc-800 ring-1 ring-zinc-700' : 'hover:bg-zinc-900'}`}>
              <span className="text-zinc-600 w-3">#{w.window_idx + 1}</span>
              <div className="flex gap-0.5 flex-1">{Object.values(w.tasks || {}).map((t, j) => <span key={j} className={`w-1.5 h-1.5 rounded-full ${STATE_DOT[t.predicted_state] || 'bg-zinc-600'}`} />)}</div>
              {w.any_escalation && <AlertTriangle className="w-2.5 h-2.5 text-red-400 shrink-0" />}
            </button>
          ))}</div>}
        </div>
        {state.sessionComplete && <div className="px-4 py-2 border-t border-zinc-800 text-[10px] text-indigo-400">Complete — {state.windows.length}w, {state.allInsights.length} insights</div>}
      </aside>

      <main className="flex-1 overflow-y-auto">
        {taskKeys.length > 0 ? (
          <div className="max-w-2xl mx-auto p-6 space-y-3">
            <div className="flex items-center justify-between mb-1">
              <div className="text-sm text-zinc-400">Window <span className="text-zinc-100 font-semibold">{(state.currentWindow?.window_idx ?? 0) + 1}</span><span className="text-zinc-600"> / {state.totalWindows}</span><span className="ml-3 text-zinc-600 text-xs">{state.currentWindow?.subject}</span></div>
              {state.currentWindow?.latency_ms && <span className="text-[10px] text-zinc-600">{Math.round(state.currentWindow.latency_ms)}ms</span>}
            </div>
            {state.currentWindow?.any_escalation && <div className="rounded-lg border border-red-500/20 bg-red-500/5 px-4 py-2 text-xs text-red-300 flex items-center gap-2"><AlertTriangle className="w-3.5 h-3.5" /><span className="font-medium">Escalation</span></div>}
            {state.processing && <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 px-4 py-2.5 flex items-center gap-2 text-xs text-zinc-500"><div className="w-1.5 h-1.5 bg-indigo-500 rounded-full animate-pulse" />{labels[state.processingStage] || 'Processing...'}</div>}
            <div className="flex items-center justify-center gap-3 py-2">
              <button onClick={() => setActiveTaskIdx(Math.max(0, activeTaskIdx - 1))} disabled={activeTaskIdx === 0} className="p-1 rounded-md hover:bg-zinc-800 text-zinc-500 disabled:opacity-20"><ChevronLeft className="w-4 h-4" /></button>
              <div className="flex gap-2">{taskKeys.map((t, idx) => { const m = TASK_META[t]; const I = m.icon; return <button key={t} onClick={() => setActiveTaskIdx(idx)} className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-medium transition-all ${idx === activeTaskIdx ? `${m.accentBg} ${m.accentText} ${m.accentBorder} border` : 'text-zinc-500 hover:text-zinc-300'}`}><I className="w-3 h-3" />{m.label}</button> })}</div>
              <button onClick={() => setActiveTaskIdx(Math.min(taskKeys.length - 1, activeTaskIdx + 1))} disabled={activeTaskIdx >= taskKeys.length - 1} className="p-1 rounded-md hover:bg-zinc-800 text-zinc-500 disabled:opacity-20"><ChevronRight className="w-4 h-4" /></button>
            </div>
            {activeTask && tasks[activeTask] && <TaskPanel task={activeTask} data={tasks[activeTask]} />}
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center h-full text-center px-8">
            <div className="w-14 h-14 rounded-2xl bg-zinc-900 border border-zinc-800 flex items-center justify-center mb-5"><Activity className="w-6 h-6 text-zinc-600" /></div>
            <h2 className="text-base font-semibold text-zinc-300 mb-1.5">Multi-Task Clinical Triage</h2>
            <p className="text-xs text-zinc-500 max-w-md leading-relaxed">Select a subject and run the simulation. Three clinical tasks run in parallel with deep RAG, CoT reasoning, and evolving knowledge graph.</p>
          </div>
        )}
      </main>
    </div>
  )
}

// ── Advanced Page ────────────────────────────────────────────────────

function AdvancedPage() {
  const [state, setState] = useState({ ...sharedState })
  const [showLegend, setShowLegend] = useState(false)
  const [secTab, setSecTab] = useState('insights')

  useEffect(() => {
    if (channel) { const h = e => { if (e.data.type === 'state') { Object.assign(sharedState, e.data.data); setState({ ...sharedState }) } }; channel.addEventListener('message', h); return () => channel.removeEventListener('message', h) }
  }, [])

  useEffect(() => {
    Promise.all([
      fetch('/state/kg').then(r => r.json()).catch(() => null),
      fetch('/state/notes').then(r => r.json()).catch(() => []),
      fetch('/state/insights').then(r => r.json()).catch(() => []),
      fetch('/state/stats').then(r => r.json()).catch(() => null),
    ]).then(([kg, notes, ins, stats]) => {
      if (kg?.nodes?.length) sharedState.knowledgeGraph = kg
      if (notes?.length) sharedState.allNotes = notes
      if (ins?.length) sharedState.allInsights = ins
      if (stats?.kg) sharedState.kgStats = stats.kg
      setState({ ...sharedState })
    })
  }, [])

  return (
    <div className="flex flex-col h-screen bg-zinc-950">
      <header className="flex items-center gap-3 px-5 py-2.5 border-b border-zinc-800 shrink-0">
        <Eye className="w-4 h-4 text-indigo-400" />
        <span className="text-sm font-semibold text-zinc-200">Advanced View</span>
        {state.processing && <span className="text-indigo-400 text-[10px] animate-pulse ml-2">{state.processingStage}</span>}
        <div className="ml-auto flex items-center gap-4 text-[10px] text-zinc-500">
          {state.kgStats && <><span>{state.kgStats.total_nodes}n</span><span>{state.kgStats.total_edges}e</span></>}
          <button onClick={() => setShowLegend(true)} className="text-indigo-400 hover:text-indigo-300 flex items-center gap-1"><HelpCircle className="w-3 h-3" />Legend</button>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Left: Notes */}
        <div className="w-[42%] border-r border-zinc-800 flex flex-col overflow-hidden">
          <div className="px-4 py-2 border-b border-zinc-800 text-[10px] uppercase tracking-wider text-zinc-500 font-medium flex items-center gap-1.5">
            <MessageSquare className="w-3 h-3" /> Clinical Notes <span className="ml-auto text-zinc-600">{state.allNotes.length}</span>
          </div>
          <div className="flex-1 overflow-y-auto p-3 space-y-3">
            {state.allNotes.length === 0 ? <div className="text-xs text-zinc-600 text-center py-12">Notes appear as the simulation runs</div> : (
              [...state.allNotes].reverse().map((n, i) => {
                const trace = state.reasoningTraces?.find(t => t.note_id === n.id)
                return <NoteCard key={i} note={n} trace={trace} />
              })
            )}
          </div>
        </div>

        {/* Right: KG + Insights/RAG */}
        <div className="flex-1 flex flex-col overflow-hidden">
          <ForceGraph graphData={state.knowledgeGraph} width={800} height={440} />

          <div className="flex border-t border-zinc-800 shrink-0">
            {[{ id: 'insights', label: 'Insights', icon: Lightbulb }, { id: 'rag', label: 'Deep RAG', icon: Search }].map(({ id, label, icon: TI }) => (
              <button key={id} onClick={() => setSecTab(id)} className={`flex items-center gap-1 px-3 py-2 text-[10px] font-medium border-b-2 ${secTab === id ? 'border-indigo-500 text-indigo-400' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}><TI className="w-3 h-3" />{label}</button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto p-3">
            {secTab === 'insights' && (
              state.allInsights.length === 0 ? <div className="text-xs text-zinc-600 text-center py-6">Insights build during simulation</div> : (
                <div className="space-y-1">{[...state.allInsights].reverse().slice(0, 20).map((ins, i) => {
                  const a = ins.a || ins.source || '?', b = ins.b || ins.target || '?'
                  return <div key={i} className="rounded border border-zinc-800 bg-zinc-900/30 px-2.5 py-1.5 text-[10px]">
                    <span className="text-blue-400">{a}</span> <span className="text-zinc-600">→</span> <span className="text-amber-400">{b}</span>
                    <span className="text-zinc-600 ml-1.5">{Math.round((ins.confidence || 0) * 100)}%</span>
                  </div>
                })}</div>
              )
            )}
            {secTab === 'rag' && (
              !state.deepRag ? <div className="text-xs text-zinc-600 text-center py-6">Deep RAG resets each session</div> : (
                <div className="space-y-2">{Object.entries(state.deepRag.documents || {}).map(([task, docs]) => (
                  <div key={task} className="space-y-1">
                    <div className="text-[9px] uppercase text-zinc-500 font-medium">{TASK_META[task]?.label} — {docs.length} docs</div>
                    {docs.map((doc, i) => <div key={i} className="rounded border border-zinc-800 bg-zinc-900/30 px-2.5 py-1.5">
                      {doc.pmid ? <a href={`https://pubmed.ncbi.nlm.nih.gov/${doc.pmid}/`} target="_blank" rel="noopener noreferrer" className="text-[10px] text-indigo-400 hover:text-indigo-300 font-medium flex items-center gap-1">{doc.title} <ExternalLink className="w-2.5 h-2.5 shrink-0" /></a> : <div className="text-[10px] text-zinc-300 font-medium">{doc.title}</div>}
                      <div className="text-[9px] text-zinc-600">{doc.authors?.split(';')[0]} — {doc.year}</div>
                      {doc.tldr && <p className="text-[9px] text-zinc-500 italic mt-0.5">{doc.tldr}</p>}
                    </div>)}
                  </div>
                ))}</div>
              )
            )}
          </div>
        </div>
      </div>
      <LegendModal isOpen={showLegend} onClose={() => setShowLegend(false)} />
    </div>
  )
}

export default function App() {
  return <Routes><Route path="/" element={<SimulationPage />} /><Route path="/advanced" element={<AdvancedPage />} /></Routes>
}

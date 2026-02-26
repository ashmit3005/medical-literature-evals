import { useState, useEffect } from 'react'
import {
  Activity, Play, Square, Wifi, WifiOff,
  ChevronDown, Clock, AlertTriangle, BarChart3
} from 'lucide-react'

const STATE_DOT = {
  stress: 'bg-red-500',
  baseline: 'bg-emerald-500',
  amusement: 'bg-amber-500',
  normal: 'bg-emerald-500',
  ventricular: 'bg-red-500',
  supraventricular: 'bg-amber-500',
  tachypnea: 'bg-orange-500',
  bradypnea: 'bg-blue-500',
  distress: 'bg-red-500',
}

const TASK_ICONS = {
  stress: '🧠',
  arrhythmia: '❤️',
  respiratory: '🫁',
}

export default function Sidebar({
  isConnected,
  isRunning,
  onStart,
  onStop,
  predictions,
  sessionStats,
  processing,
}) {
  const [tasks, setTasks] = useState([])
  const [selectedTask, setSelectedTask] = useState('stress')
  const [subjects, setSubjects] = useState([])
  const [selectedSubject, setSelectedSubject] = useState('')
  const [maxWindows, setMaxWindows] = useState(15)
  const [delaySeconds, setDelaySeconds] = useState(2)

  useEffect(() => {
    fetch('/tasks')
      .then(r => r.json())
      .then(data => {
        setTasks(data)
        if (data.length > 0) setSelectedTask(data[0].id)
      })
      .catch(console.error)
  }, [])

  useEffect(() => {
    fetch(`/subjects?task=${selectedTask}`)
      .then(r => r.json())
      .then(data => {
        setSubjects(data)
        if (data.length > 0) setSelectedSubject(data[0].id)
      })
      .catch(console.error)
  }, [selectedTask])

  const handleStart = () => {
    onStart({
      task: selectedTask,
      subject: selectedSubject,
      max_windows: maxWindows,
      delay_seconds: delaySeconds,
    })
  }

  const selectedInfo = subjects.find(s => s.id === selectedSubject)
  const taskDisplayName = tasks.find(t => t.id === selectedTask)?.display_name || selectedTask

  return (
    <aside className="w-72 border-r border-zinc-800 bg-zinc-950 flex flex-col h-screen shrink-0">
      {/* Header */}
      <div className="px-5 py-5 border-b border-zinc-800">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-indigo-500/20 flex items-center justify-center">
            <Activity className="w-4 h-4 text-indigo-400" />
          </div>
          <div>
            <h1 className="text-sm font-semibold text-zinc-100">Clinical Triage</h1>
            <p className="text-[11px] text-zinc-500">Multi-Task Copilot</p>
          </div>
        </div>
      </div>

      {/* Connection */}
      <div className="px-5 py-3 border-b border-zinc-800 flex items-center gap-2 text-xs">
        {isConnected ? (
          <>
            <Wifi className="w-3 h-3 text-emerald-400" />
            <span className="text-emerald-400">Connected</span>
          </>
        ) : (
          <>
            <WifiOff className="w-3 h-3 text-zinc-500" />
            <span className="text-zinc-500">Disconnected</span>
          </>
        )}
        {processing && (
          <span className="ml-auto text-indigo-400 animate-pulse">Processing...</span>
        )}
      </div>

      {/* Controls */}
      <div className="px-5 py-4 border-b border-zinc-800 space-y-3">
        <label className="block">
          <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">Clinical Task</span>
          <div className="relative mt-1">
            <select
              value={selectedTask}
              onChange={e => setSelectedTask(e.target.value)}
              disabled={isRunning}
              className="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-200 appearance-none cursor-pointer disabled:opacity-50 focus:outline-none focus:border-indigo-500"
            >
              {tasks.map(t => (
                <option key={t.id} value={t.id}>
                  {TASK_ICONS[t.id] || '📊'} {t.display_name}
                </option>
              ))}
            </select>
            <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500 pointer-events-none" />
          </div>
        </label>

        <label className="block">
          <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">Subject</span>
          <div className="relative mt-1">
            <select
              value={selectedSubject}
              onChange={e => setSelectedSubject(e.target.value)}
              disabled={isRunning}
              className="w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-200 appearance-none cursor-pointer disabled:opacity-50 focus:outline-none focus:border-indigo-500"
            >
              {subjects.map(s => (
                <option key={s.id} value={s.id}>
                  {s.id} — {s.total_windows} windows
                </option>
              ))}
            </select>
            <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500 pointer-events-none" />
          </div>
        </label>

        {selectedInfo && (
          <div className="flex gap-2 text-[11px]">
            {Object.entries(selectedInfo.label_distribution || {}).map(([label, count]) => (
              <span key={label} className="text-zinc-500">
                <span className={`inline-block w-1.5 h-1.5 rounded-full ${STATE_DOT[label] || 'bg-zinc-600'} mr-1`} />
                {count}
              </span>
            ))}
          </div>
        )}

        <label className="block">
          <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">Windows</span>
          <input
            type="number"
            min={1}
            max={100}
            value={maxWindows}
            onChange={e => setMaxWindows(Number(e.target.value))}
            disabled={isRunning}
            className="mt-1 w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-200 disabled:opacity-50 focus:outline-none focus:border-indigo-500"
          />
        </label>

        <label className="block">
          <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">Delay (seconds)</span>
          <input
            type="number"
            min={0}
            max={30}
            step={0.5}
            value={delaySeconds}
            onChange={e => setDelaySeconds(Number(e.target.value))}
            disabled={isRunning}
            className="mt-1 w-full bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-200 disabled:opacity-50 focus:outline-none focus:border-indigo-500"
          />
        </label>

        {!isRunning ? (
          <button
            onClick={handleStart}
            disabled={!selectedSubject}
            className="w-full flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-zinc-700 text-white text-sm font-medium rounded-lg px-4 py-2.5 transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            Start Session
          </button>
        ) : (
          <button
            onClick={onStop}
            className="w-full flex items-center justify-center gap-2 bg-zinc-800 hover:bg-zinc-700 text-zinc-300 text-sm font-medium rounded-lg px-4 py-2.5 transition-colors border border-zinc-700"
          >
            <Square className="w-3.5 h-3.5" />
            Stop
          </button>
        )}
      </div>

      {/* Session Stats */}
      {predictions.length > 0 && (
        <div className="px-5 py-3 border-b border-zinc-800">
          <div className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium mb-2">Session</div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="bg-zinc-900 rounded-lg px-3 py-2">
              <div className="text-zinc-500">Predictions</div>
              <div className="text-zinc-100 font-semibold">{predictions.length}</div>
            </div>
            <div className="bg-zinc-900 rounded-lg px-3 py-2">
              <div className="text-zinc-500">Avg Conf</div>
              <div className="text-zinc-100 font-semibold">
                {Math.round(predictions.reduce((a, p) => a + p.confidence, 0) / predictions.length * 100)}%
              </div>
            </div>
            <div className="bg-zinc-900 rounded-lg px-3 py-2">
              <div className="text-zinc-500">Accuracy</div>
              <div className="text-zinc-100 font-semibold">
                {Math.round(predictions.filter(p => p.predicted_state === p.ground_truth).length / predictions.length * 100)}%
              </div>
            </div>
            <div className="bg-zinc-900 rounded-lg px-3 py-2">
              <div className="text-zinc-500">Escalations</div>
              <div className="text-zinc-100 font-semibold">
                {predictions.filter(p => p.escalation_risk).length}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Timeline */}
      <div className="flex-1 overflow-y-auto px-5 py-3">
        <div className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium mb-2">Timeline</div>
        {predictions.length === 0 ? (
          <p className="text-xs text-zinc-600">No predictions yet</p>
        ) : (
          <div className="space-y-1">
            {[...predictions].reverse().map((p, i) => (
              <div key={i} className="flex items-center gap-2 text-xs py-1.5 px-2 rounded-md hover:bg-zinc-900 transition-colors">
                <span className={`w-2 h-2 rounded-full shrink-0 ${STATE_DOT[p.predicted_state] || 'bg-zinc-600'}`} />
                <span className="text-zinc-300 truncate flex-1">
                  #{p.window_idx}
                  {p.predicted_state !== p.ground_truth && (
                    <span className="text-red-400 ml-1">✗</span>
                  )}
                </span>
                <span className="text-zinc-500">{Math.round(p.confidence * 100)}%</span>
                {p.escalation_risk && <AlertTriangle className="w-3 h-3 text-red-400 shrink-0" />}
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  )
}

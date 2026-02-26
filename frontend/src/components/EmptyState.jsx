import { Activity } from 'lucide-react'

export default function EmptyState() {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center px-8">
      <div className="w-16 h-16 rounded-2xl bg-zinc-900 border border-zinc-800 flex items-center justify-center mb-6">
        <Activity className="w-7 h-7 text-zinc-600" />
      </div>
      <h2 className="text-lg font-semibold text-zinc-300 mb-2">
        No active session
      </h2>
      <p className="text-sm text-zinc-500 max-w-md leading-relaxed">
        Select a clinical task and subject, then start a session.
        The system streams physiological sensor windows and provides
        real-time predictions with evidence-backed clinical explanations.
      </p>
      <div className="mt-8 grid grid-cols-4 gap-5 text-center">
        <div>
          <div className="text-2xl font-bold text-zinc-600">3</div>
          <div className="text-[11px] text-zinc-600 mt-1">Clinical tasks</div>
        </div>
        <div>
          <div className="text-2xl font-bold text-zinc-600">33</div>
          <div className="text-[11px] text-zinc-600 mt-1">Papers indexed</div>
        </div>
        <div>
          <div className="text-2xl font-bold text-zinc-600">177</div>
          <div className="text-[11px] text-zinc-600 mt-1">Evidence chunks</div>
        </div>
        <div>
          <div className="text-2xl font-bold text-zinc-600">15</div>
          <div className="text-[11px] text-zinc-600 mt-1">Subjects</div>
        </div>
      </div>
      <div className="mt-6 flex gap-3 text-xs text-zinc-600">
        <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-indigo-500/50" />Stress Triage</span>
        <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-red-500/50" />Arrhythmia</span>
        <span className="flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-cyan-500/50" />Respiratory</span>
      </div>
    </div>
  )
}

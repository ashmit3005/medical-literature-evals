import { AlertTriangle } from 'lucide-react'

export default function EscalationBanner({ reason }) {
  if (!reason) return null

  return (
    <div className="animate-pulse-glow rounded-xl border border-red-500/30 bg-red-500/10 px-5 py-4 flex items-center gap-3 mb-6">
      <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
      <div>
        <div className="text-sm font-semibold text-red-300">Escalation Risk Detected</div>
        <div className="text-xs text-red-400/80 mt-0.5">{reason}</div>
      </div>
    </div>
  )
}
